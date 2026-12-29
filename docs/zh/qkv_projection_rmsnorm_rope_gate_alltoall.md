<!-- Copyright 2026 The xLLM Authors. All Rights Reserved.
SPDX-License-Identifier: Apache-2.0 -->

# QkvProjectionRmsnormRopeGateAlltoall 算子设计

## 产品支持情况

| 产品 | 是否支持 |
| --- | :---: |
| Ascend 950PR | √（已验证单机 2 卡和 8 卡） |
| Ascend 950DT | 未验证 |
| Atlas A3 训练系列产品/Atlas A3 推理系列产品 | √（仅 Ascend 910_93） |
| Atlas A2 训练系列产品/Atlas A2 推理系列产品 | × |

## 功能说明

`QkvProjectionRmsnormRopeGateAlltoall` 把注意力块的 QKV 投影、Q 和 K 的 RMSNorm、RoPE、门控，与 Ulysses
序列并行的 head all-to-all 融合成一个 kernel。输入与仓库里已有的 `QkvProjectionRmsnormRopeGate` 相同，区别在
输出：每个 head 直接写到 all-to-all 之后拥有它的 rank，q、k、v 出来时就是 all-to-all 之后的布局。

Ulysses 的做法是每个 rank 先对自己的序列分片算出全部 head 的 Q、K、V，再按 head 做 all-to-all，每个 rank
留下一段 head、拿到所有 rank 的序列分片。融合之前这条路径是「投影算子 → 打包 → all-to-all → 拆分与拷贝」，
其中好几步都要把整份 q、k、v 在全局内存里再读写一遍。融合之后，本 rank 拥有的 head 直接写进输出，其余 head
写进拥有者的窗口，不再经过打包和 all-to-all 算子。

### 计算步骤

记 `Q` 为 Q head 数，`KV` 为 KV head 数，head 的维度固定为 128，`rows` 为本 rank 的行数。

```text
1. 投影：r = x @ weightᵀ，形状 [rows, (Q + 2 × KV) × 128 + Q]，fp32 累加，结果舍入到 bf16。
   weight 的行依次是：Q 的各个 head（每个 128 行）、K 与 V 交错的各个 head（K0、V0、K1、V1 …，每个 128 行）、
   Q 个门控值（每个 1 行）。
2. 后处理，按 128 列一个 head 进行，gate 无 head 语义：
   Q、K（A3 舍入顺序）：逐 head 做 RMSNorm 和 rotate_half RoPE（Q 用 q_gamma，K 用 k_gamma）
       x̂        = bf16(r · rsqrt(mean(r²) + 1e-6) · gamma)        先舍入到 bf16 再做 RoPE
       cos      = bf16(rope[row][0:64])，sin = bf16(rope[row][64:128])，各自转回 float32
       y[0:64]   = bf16( bf16(x̂[0:64] · cos) − bf16(x̂[64:128] · sin) )
       y[64:128] = bf16( bf16(x̂[64:128] · cos) + bf16(x̂[0:64] · sin) )
   V：原样输出
   gate：sigmoid(r)，float32 计算（取负、exp、加 1、取倒数），舍入到 bf16
3. all-to-all：每个 head 写到拥有它的 rank（见「head 的归属与输出布局」）。
```

A5 使用同样的输入布局和旋转方向。投影结果和位置表按 bf16 读取，向量核用 fp32 计算归一化系数，
将 gamma 乘到正弦和余弦系数上，旋转结束后转回 bf16。单独的前端算子和带通信的前端算子共享这段计算。

### 使用范围

| 维度 | 范围 | 超出时行为 |
| --- | --- | --- |
| 用途 | joyo v2 的 QKV 投影与 Ulysses 的 head all-to-all | — |
| `x` | `[1, rows, 6144]`，只支持单个 batch，`rows > 0` | tiling / 形状推断拒绝 |
| `weight` | `[columns, 6144]`，`columns = (Q + 2 × KV) × 128 + Q` | tiling / 形状推断拒绝 |
| head 数 | 由 `weight` 的列数推出：`Q = columns mod 128`，`KV = (columns ÷ 128 − Q) ÷ 2`；要求 `Q > 0`、`KV > 0`、`KV ≤ 8192` | tiling / 形状推断拒绝 |
| rank 数 | 2、4、8 或 16；`Q` 和 `KV` 都能被 rank 数整除；`Q` 是 `KV` 的整数倍 | tiling / 形状推断拒绝 |
| 行数 | `rows × rank 数` 不超过 2³¹ − 1 | tiling 拒绝 |
| 数据类型 | `x`、`weight`、`q_gamma`、`k_gamma` 和输出为 bf16，`rope` 为 float32 | 算子原型拒绝 |
| 平台 | A3 至少 24 个 Cube 核、48 个向量核。A5 每个参与计算的 Cube 核需配两个向量核 | tiling 拒绝 |
| 窗口 | 通信域的窗口要放得下一个分块（见「窗口分块」） | A5 触发设备错误。A3 跳过通信，输出不完整 |

「`Q` 是 `KV` 的整数倍」是因为一个 KV head 对应的几个 Q head 总是一起发往同一个 rank。

## 符号与形状

以 joyo v2 在 16 rank 上的形状为例（每 rank `rows = 15555`，`Q = 48`，`KV = 16`）：

| 名称 | 方向 | 数据类型 | 形状 | 示例 |
| --- | --- | --- | --- | --- |
| `x` | 输入 | bf16 | `[1, rows, 6144]` | `[1, 15555, 6144]` |
| `weight` | 输入 | bf16 | `[(Q + 2 × KV) × 128 + Q, 6144]` | `[10288, 6144]` |
| `q_gamma` | 输入 | bf16 | `[128]` | |
| `k_gamma` | 输入 | bf16 | `[128]` | |
| `rope` | 输入 | float32 | `[rows, 128]`，每行前 64 个是 cos、后 64 个是 sin | `[15555, 128]` |
| `q` | 输出 | bf16 | `[rows × rank 数, Q ÷ rank 数, 128]` | `[248880, 3, 128]` |
| `k`、`v` | 输出 | bf16 | `[rows × rank 数, KV ÷ rank 数, 128]` | `[248880, 1, 128]` |
| `gate` | 输出 | bf16 | `[1, rows, Q]`，不做 all-to-all | `[1, 15555, 48]` |

属性：

| 名称 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `group` | String（必填） | — | HCCL 通信域名 |
| `world_size` | Int（必填） | — | 通信域的 rank 数 |
| `k_shift` | Int | `1` | 取值 0 到 2。仅 A3 使用，让 K 方向的分块访问顺序与未融合的投影算子保持一致（见「精度」） |
| `call_tag` | Int（必填） | — | 本次调用的标签，取值 1 到 2³¹ − 1（见「调用标签」） |

## aclnn 接口

```cpp
aclnnStatus aclnnQkvProjectionRmsnormRopeGateAlltoallGetWorkspaceSize(
    const aclTensor *x, const aclTensor *weight, const aclTensor *qGamma, const aclTensor *kGamma,
    const aclTensor *rope, const char *group, int64_t worldSize, int64_t kShift, int64_t callTag,
    const aclTensor *q, const aclTensor *k, const aclTensor *v, const aclTensor *gate,
    uint64_t *workspaceSize, aclOpExecutor **executor);

aclnnStatus aclnnQkvProjectionRmsnormRopeGateAlltoall(
    void *workspace, uint64_t workspaceSize, aclOpExecutor *executor, aclrtStream stream);
```

PyTorch 侧的绑定在 `test/python_test/RegisterOps.cpp`：

```python
import custom_ops_lib
q = torch.empty(rows * world_size, q_heads // world_size, 128, dtype=torch.bfloat16, device="npu:0")
k = torch.empty(rows * world_size, kv_heads // world_size, 128, dtype=torch.bfloat16, device="npu:0")
v = torch.empty_like(k)
gate = torch.empty(1, rows, q_heads, dtype=torch.bfloat16, device="npu:0")
custom_ops_lib.qkv_projection_rmsnorm_rope_gate_alltoall(
    x, weight, q_gamma, k_gamma, rope, hcom, world_size, k_shift, call_tag, q, k, v, gate)
```

四个输出都由调用方预先分配，算子原位写入。调用前的准备与 [`AlltoallGateMatmul`](./alltoall_gate_matmul.md)
相同：通信域上先完成过一次集合通信；同一个通信域上使用窗口的算子依次执行。

## 实现说明

### 总体结构

投影、RMSNorm、RoPE 和门控的计算与 `QkvProjectionRmsnormRopeGate` 相同，形状的校验共用它的约定文件
`qkv_projection_rmsnorm_rope_gate_contract.h`。本算子在它的输出阶段加了「按 head 的归属写出」。

| 硬件 | Cube 核数 | 每个投影块 | 每个向量子核处理的行数 |
| --- | --- | --- | --- |
| A3 | 24 | 128 × 128 | 64 |
| A5 | 处理器可用核数，最多 32 | 256 × 128 | 128 |

每个 Cube 核配两个向量子核。Cube 核将 fp32 累加结果转成 bf16，写入双缓冲工作区。
两个向量子核搬完各自的半块就归还槽位，让下一块矩阵乘与本块后处理重叠。
门控列做 sigmoid，Q、K 做 RMSNorm 和 RoPE，V 直接写出。
额外工作区字节数为 `Cube 核数 × 2 个槽位 × 行块高度 × 128 × 2`。

A5 将相邻的 4 个行块编为一组，先让不同的输入行块复用同一组权重，再沿列方向推进。
相邻组按相反的列顺序扫描，减少重复读取权重。Cube 和向量核使用相同的任务映射。

### head 的归属与输出布局

```text
KV head j：由 rank  j ÷ (KV ÷ rank 数) 拥有，在这个 rank 的输出里是第  j mod (KV ÷ rank 数) 个 head。
Q head 按它所属的 KV group 一起走。每个 KV group 有 g = Q ÷ KV 个 Q head：
  第 i 个 Q head 属于第 i ÷ g 个 group，group 的归属规则与 KV head 相同。
输出的行：第 s × rows 到 (s + 1) × rows − 1 行来自 rank s。
```

本 rank 拥有的 head 直接写进自己的输出；其余的 head 写进拥有者窗口里属于本 rank 的槽位，之后由拥有者
拷进它的输出。

### 窗口分块

窗口一次放不下全部行，所以按行分成若干个分块处理，每个分块包含整数个行块。窗口的布局是：

```text
[数据令牌区][消费令牌区][分块槽位：每个源 rank 一块][空闲][末尾 4 KB 不使用]
```

- **末尾的 4 KB 不使用**：与它共用通信域的 `AlltoallGateMatmul` 把同步标志放在那里。
- **分块槽位**：每个源 rank 一块，里面按 `[Q 的各个 head][K 的各个 head][V 的各个 head]` 存放该 rank 发来
  的一个分块的数据，每个 head 是一个 `[分块的行数, 128]` 的平面。一行在一个源 rank 的槽位里占
  `(Q ÷ rank 数 + 2 × KV ÷ rank 数) × 256` 字节。
- **分块数**：取满足下面条件的最小分块数（最多 64 个）：

```text
rank 数 × 最大分块的行数 × 每行字节数 ≤ 窗口大小 − 两个令牌区（A3 为 12 MiB，A5 为 16 MiB）− 4 KB
```

A5 使用 HCCL AIV 引擎，通过 `windowsIn[rank]` 访问各卡的输入窗口。多分块时，除最后一个分块外，
每个分块包含整数个行组，每组 1024 行。当前模型每组数据占 20 MiB，窗口还需容纳令牌区和标志区。

A3 按默认 200 MiB 的窗口和上面的示例形状推算：窗口可用约 188 MiB；一行占 `(3 + 2 × 1) × 256 = 1280` 字节；
不分块时需要 `16 × 15616 × 1280 ≈ 305 MiB`，放不下；分成两个分块后，每个分块 61 个行块、7808 行，需要
`16 × 7808 × 1280 ≈ 152.5 MiB`，放得下。所以这个形状分成两个分块。

### 握手

窗口的槽位按分块复用，所以每处理完一个分块都要确认两件事：各对端发来的数据已经到齐，本 rank 写进各对端
窗口的数据已经被读走。这两件事各用一种令牌表示。

令牌区里，每个 rank 的每个向量核各有一个令牌块（A3 最多 16 × 48 个，A5 最多 16 × 64 个），在两个区里各一份。数据令牌表示「我这个
向量核负责的这一分块数据已经写进你的窗口」，消费令牌表示「我已经把你发来的这一分块数据拷走了」。一个
令牌块是 8 KB，与一段数据行的形状相同，用同一个拷贝描述符写在同一条 MTE3 流水上，紧跟在它所宣告的数据
后面，中间不夹更小的写入。

每处理完一个分块，每个向量核依次做：

```text
1. 等本核的 MTE3 流水排空，确认写往各对端窗口的数据都已经发出。
2. 向每个对端的窗口写入本核的数据令牌。
3. 等到每个对端的每个向量核的数据令牌都到达本 rank 的窗口。
4. 拷出：把各对端槽位里的 head 拷进本 rank 的 q、k、v。各向量核分摊这项工作，一次在片上缓冲里最多放
   6 个 16 KB 的平面。
5. 等拷出的 MTE3 流水排空，向每个对端的窗口写入本核的消费令牌。
6. 等到每个对端的每个向量核的消费令牌都到达本 rank 的窗口。
```

没有分到这个分块任务的向量核也要执行这组步骤。最后一个分块的步骤 6 结束时，所有对端都已经读走本 rank
的数据，之后共用这块窗口的下一个算子才能开始覆盖槽位。

几个设计要点：

- **令牌用 DMA 写进对端的窗口，而不是用标量写标志**。原因有两个：一个向量核写出的标志不能代表其它向量核
  还在各自流水上写的数据；而在本 rank 的窗口里设置的标志，对端也没法轮询，内核里对标量读取远端内存读到
  的一直是旧值。所以数据令牌与数据走同一条流水、由同一个向量核发出，对端等到某个源 rank 的全部数据令牌
  才读它的槽位。
- **令牌的身份只放在末尾的 32 字节里，等待时也只读这 32 字节**。末尾 32 字节的前 4 个字是
  「分块序号 × 2 + 令牌种类」，后 4 个字是本次调用的标签，两部分都与期望值相等才算数。令牌块与数据
  走同一条流水、排在数据之后，它的最后一行到达就表示它宣告的数据已经到达。一次写入按地址顺序落地，
  只读末尾就不会把写了一半的令牌当成完整的。标签与分块序号分开比较，是为了不让之前某次调用留下的
  令牌被当成本次的信号（见「调用标签」）。
- **等待不设上限**。一个 rank 可能因为主机繁忙而很晚才启动本次调用，这时如果放弃等待继续执行，会读到还在
  写入中的槽位。
- **窗口不可用时的处理**：内核在运行时读取窗口上下文、校验通信域大小并计算分块数。
  如果上下文无效、rank 数与 `world_size` 不一致，或最多 64 个分块仍放不下数据，
  A5 触发设备异常（`AscendC::Trap()`）。A3 跳过跨卡交换，仅写出 rank 0 对应的本地部分，
  其余输出不完整。调用方应确保通信窗口满足容量要求。

### 调用标签

窗口的内存在进程之间和调用之间被重复使用，留在窗口里的令牌不能被下一次调用当成本次的信号。所以每次调用
都要带一个标签 `call_tag`：所有 rank 传入同一个值，每次调用换一个值。标签、分块序号和令牌种类都写在
令牌块末尾的 32 字节里（标签在后 4 个字，分块序号和种类在前 4 个字），等待时两部分分别与期望值比较。

两部分必须分开比较。早先的版本把标签、分块序号和令牌种类混算成一个 32 位数，不同的「标签、分块」组合会
得到相同的数值：标签 1 的第 1 块与标签 1162487390 的第 0 块，数据令牌都是 `0x60ea27ee`，消费令牌也都相同。
一次调用结束时，留在窗口里的是最后一个分块的令牌。如果下一次调用恰好用了这样一个标签，而某个 rank 比它的
对端早开始，它就会把这些旧令牌当成第一个分块已经到达的信号，把上一次调用的数据拷进输出。分开存放之后，
只有标签、分块序号和令牌种类全都相同才会通过，而同一次调用的同一个分块只宣告一次。

标签放在末尾而不是开头，是因为一次写入先落地开头、后落地末尾。假如开头放标签、末尾放分块序号和种类，
那么上一次调用只有一个分块时（行数少），旧令牌末尾的数值与新调用第 0 块的相同；新令牌只写了一半时，
开头已经是新的标签，末尾还是旧的数值，两处比较都会通过，而令牌的最后一行还没有到，算子可能去读还没
写完的数据。只读末尾就没有这个时间窗口：最后一行没到时，读到的仍是旧令牌的标签。

标签的生成约定是：低 16 位放进程内的会话编号，高位放此前的调用次数。只要满足「各 rank 相同、每次调用不同」，
用别的方式生成也可以。

### 调试开关

`XLLM_QKV_A2A_DBG` 是只用于定位问题的位掩码：

| 位 | 作用 |
| --- | --- |
| bit 0 | 把 HCCL 上下文和等待的统计信息写进 `gate` 的前 64 行（这几行因此不会被写出） |
| bit 6 | 让等待有上限（超过 40 万次自旋就放弃并记录）。放弃之后可能在数据到齐之前就拷出 |
| bit 8 | 在 `gate` 的开头记录各个向量核当前所处的阶段 |

## 精度

q、k、v 与「`QkvProjectionRmsnormRopeGate` 加模型的 reshard」逐位相同，`gate` 与未融合的算子逐位相同，
测试用 `torch.equal` 检查。对照独立的线性层和 SplitQkvNormRope 时，还要考虑以下数值差异。


- Fixpipe 把 fp32 的累加结果舍入成 bf16 之后再做后处理，舍入的位置与单独的投影算子相同；
- A3 的 `k_shift` 让 K 方向的分块访问顺序与未融合的投影算子一致，这样 fp32 累加的顺序也一致。它只在参考头数
  （48 个 Q head、16 个 KV head）下、行数小于 4096 时起作用，并且只改变少数几个小行数下的顺序。

- A5 不使用 `k_shift`。独立的矩阵乘和归一化可能采用不同的归约顺序，需单独验证数值误差。

## 性能

A3 模型形状（16 rank，每 rank 15555 行，48 个 Q head、16 个 KV head，30 次迭代取各 rank 中位数的中位数）：
本算子 9.71 ms，未融合的路径（投影算子、打包、all-to-all、拷贝）14.74 ms。同一台机器上不同时间段的
数字会整体偏移约 0.3 ms（两小时前是 9.4 ms 对 14.4 ms），比较要在同一时间段内进行。

在 joyo v2 模型里同时启用本算子和 `AlltoallGateMatmulRmsnormGateAdd`（xllm 侧的接入代码不在本仓库）：
16 rank 的 50 步运行快 1.55%，蒸馏模型的 8 步请求快 2% 到 3.5%。

## 测试

`test/python_test/test_qkv_projection_rmsnorm_rope_gate_alltoall.py`，依赖 `custom_ops_lib`（由
`test/python_test/RegisterOps.cpp` 构建）和 `ASCEND_CUSTOM_OPP_PATH` 指向的算子包。

- 数值用例：每个 rank 上先调用未融合的 `qkv_projection_rmsnorm_rope_gate`，再做与模型相同的 reshard
  （拼接、`all_to_all_single`、拆分），与本算子的 q、k、v、`gate` 逐位比较；调用前用 NaN 填充的输出被完全
  覆盖；换一个 `call_tag` 再调用一次，结果逐位相同。同样的检查还在 2048 行（正好一个分块）上再做一遍。
- 拒绝用例：4 个 Q head、8 个 KV head。两个头数都能被 rank 数整除，但每个 KV head 对应的 Q head 数不是整数，
  tiling 必须在每个 rank 上拒绝这次调用。这个用例需要 2 个或 4 个 rank，其它 rank 数下跳过。
- 迟到的对端：先用标签 1 调用一次，再用标签 1162487390（在早先的混合编码下，它的第 0 块令牌与标签 1 的
  第 1 块令牌数值相同）调用一次，rank 0 立即开始，其余 rank 晚 3 秒开始。rank 0 必须等到对端的数据，输出
  与参考逐位相同。在早先的编码下，rank 0 会靠旧令牌通过第一个分块并接着宣告第二个分块，对端等不到第一个
  分块的令牌，这次调用不会返回；所以这个用例给各 rank 限定了时间（300 秒）。参考在第一次融合调用之前
  算好，两次融合调用之间没有集合通信。

| 环境变量 | 默认值 | 含义 |
| --- | --- | --- |
| `WORLD_SIZE` | `2` | rank 数 |
| `QKV_A2A_ROWS` | `15555` | all-to-all 之前每个 rank 的行数 |

```bash
cd test/python_test
python3 setup.py build bdist_wheel && pip3 install --force-reinstall --no-deps dist/custom_ops_lib*.whl
WORLD_SIZE=16 python3 -m pytest -q test_qkv_projection_rmsnorm_rope_gate_alltoall.py
```

## 构建

与 [`AlltoallGateMatmul`](./alltoall_gate_matmul.md#构建) 相同。

## 已知限制

| 限制 | 说明 |
| --- | --- |
| 形状固定 | hidden 为 6144、head 维度为 128、单个 batch |
| 已验证 Ascend 910_93、Ascend 950PR 和 bf16 | 其它产品未验证，仅支持 bf16 |
| A3 的窗口上下文在 CANN 9.0.0 上核对过 | 窗口地址是按 CANN 9.0 工具包里的 HCCL 上下文布局读取的，与 `AlltoallGateMatmul` 用的是同一种结构；更新的版本没有检查 |
| 窗口的大小在算子之外决定 | 放不下时 A5 触发设备错误。A3 跳过通信，输出不完整，算子不报错 |
| 对端不启动时一直等待 | 等待不设上限，靠流超时暴露 |
| 使用窗口的算子在同一个通信域上必须依次执行 | 它们共用一块窗口 |
| 模型内的 profile 里耗时明显高于算子级测量 | 各 rank 到达本算子的时刻不一致时，先到的 rank 在第一个握手处等待，等待的时间计入本算子 |

## 文件清单

路径相对 `xllm_ops/mc2/qkv_projection_rmsnorm_rope_gate_alltoall/`。

| 文件 | 作用 |
| --- | --- |
| `op_host/qkv_projection_rmsnorm_rope_gate_alltoall_def.cpp` | 算子原型：5 个输入、4 个属性、4 个输出 |
| `op_host/qkv_projection_rmsnorm_rope_gate_alltoall_infershape.cpp` | 输出形状与数据类型推断 |
| `op_host/qkv_projection_rmsnorm_rope_gate_alltoall_tiling.cpp`、`.h` | 形状与属性校验、tiling 数据 |
| `op_host/op_api/aclnn_qkv_projection_rmsnorm_rope_gate_alltoall.h`、`.cpp` | aclnn 两段式接口 |
| `op_kernel/qkv_projection_rmsnorm_rope_gate_alltoall.cpp` | 内核：矩阵乘、后处理、按 head 归属写出、分块与握手 |
| `op_kernel/qkv_a2a_window.h` | 窗口与令牌的访问 |
| `op_kernel/qkv_projection_rmsnorm_rope_gate_common.h` | 常量：hidden、分块大小、工作区大小 |
| `op_kernel/private_include/catlass/gemm/block/block_mmad_pingpong.hpp` | 矩阵乘块计算（catlass 头文件的本地副本） |
| `test/python_test/test_qkv_projection_rmsnorm_rope_gate_alltoall.py` | pytest 用例 |
| `test/python_test/RegisterOps.cpp` | PyTorch 侧绑定 |
