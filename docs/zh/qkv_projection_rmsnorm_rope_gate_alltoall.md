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
| `weight` | `[columns, 6144]`，`columns = (Q + 2 × KV) × 128 + Q`；A3 和 A5 均支持 ND 和分形 NZ | tiling / 形状推断拒绝 |
| head 数 | 由 `weight` 的列数推出：`Q = columns mod 128`，`KV = (columns ÷ 128 − Q) ÷ 2`；要求 `Q > 0`、`KV > 0`、`KV ≤ 8192` | tiling / 形状推断拒绝 |
| rank 数 | 2、4、8 或 16；`Q` 和 `KV` 都能被 rank 数整除；`Q` 是 `KV` 的整数倍 | tiling / 形状推断拒绝 |
| 行数 | `rows × rank 数` 不超过 2³¹ − 1 | tiling 拒绝 |
| 数据类型 | `x`、`weight`、`q_gamma`、`k_gamma` 和输出为 bf16，`rope` 为 float32 | 算子原型拒绝 |
| 平台 | A3 至少 24 个 Cube 核、48 个向量核。A5 每个参与计算的 Cube 核需配两个向量核 | tiling 拒绝 |
| 通信窗口 | 窗口上下文有效，rank 数与 `world_size` 一致，且能在 64 个分块内完成交换（见「窗口分块」） | 若无法生成有效的分块方案，A5 调用 `AscendC::Trap()`。A3 跳过跨卡交换，Q/K/V 输出不完整 |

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

**权重的格式。** A3 和 A5 均可直接传行优先（ND）权重。选择分形 NZ 时，在模型加载阶段用
`torch_npu.npu_format_cast(weight, 29)` 转换一次，之后每次调用直接使用，算子内部不做格式转换。NZ 权重的逻辑形状仍是
`[columns, 6144]`，存储形状是 `[6144 ÷ 16][⌈columns ÷ 16⌉][16][16]`（每个分形放 16 个 K、16 列，列数不是 16 的整数倍时
补齐）。tiling 读出权重实际的格式，写进 tiling 数据的 `weightNz`，内核据此选择读取方式。

A5 的本地投影与融合通信算子均按传入的权重格式选择读取路径。ND 路径在从 GM 搬到 L1 时转换布局。
NZ 路径按 16 个 K 元素一组直接搬入 L1。即使省略本地 gate 输出，源数据的跨组步长仍按包含 gate 的完整权重计算。
由于搬运指令的步长限制，A5 的 NZ 权重要求 `columns` 向上补齐到 16 的倍数后不超过 65,520。
本仓库的测试绑定通过 `QkvWeight` 传递真实存储格式和存储形状，普通 ND 权重沿用原有转换。

PyTorch 侧的绑定要把权重的真实格式告诉算子。`EXEC_NPU_CMD` 所用的 `pytorch_npu_helper.hpp` 只按维数给张量标格式，
二维张量一律标成 ND；把 NZ 的张量直接交给它，算子会按行优先去读 NZ 的字节，结果错误而且不报错。下面的做法在
2026-12-26 验证过（模型的形状，以及列数不是 16 的整数倍的 2 个 Q head、2 个 KV head）：用一个只负责转换的包装类型交给
`EXEC_NPU_CMD`，为它提供 `ConvertType`，按 torch_npu 交给内置 matmul 的方式构造 aclTensor：视图是二维的逻辑形状，
存储形状另行给出。

```cpp
struct NzWeight { const torch::Tensor& tensor; };

aclTensor* ConvertType(const NzWeight& weight) {
  static const auto aclCreateTensor = GET_OP_API_FUNC(aclCreateTensor);
  const int64_t columns = weight.tensor.size(0), hidden = weight.tensor.size(1);
  const int64_t view[2] = {columns, hidden};                                  // 逻辑形状
  const int64_t strides[2] = {hidden, 1};
  const int64_t storage[4] = {hidden / 16, (columns + 15) / 16, 16, 16};      // 补齐后的存储形状
  int64_t size = static_cast<int64_t>(weight.tensor.storage().nbytes()) / weight.tensor.itemsize();
  return aclCreateTensor(view, 2, ACL_BF16, strides, 0, ACL_FORMAT_FRACTAL_NZ, storage, 4,
                         weight.tensor.storage().mutable_data());
}
// 调用时第二个参数换成 NzWeight{weight}；行优先的权重仍直接传张量。
```

只把 4 维的存储形状当作张量形状交给算子也能得到正确的结果，但前提是列数是 16 的整数倍：补齐会掩盖真实的列数，
算子也就推不出 head 数。

另一种做法是调用 torch_npu 导出的 `::ConvertType(const at::Tensor&)`（`libtorch_npu.so`，内置算子走的就是它），
它从张量上读出存储格式和存储形状，同样验证通过。它是 torch_npu 内部的符号，依赖它的版本，上面的写法只依赖公开的
acl 接口。

## 实现说明

### 总体结构

投影、RMSNorm、RoPE 和门控的计算与 `QkvProjectionRmsnormRopeGate` 相同，形状的校验共用它的约定文件
`qkv_projection_rmsnorm_rope_gate_contract.h`。本算子在它的输出阶段加了「按 head 的归属写出」。

#### A3

- 内核按 1 个 Cube 核配 2 个向量核的方式启动，固定使用 24 个 Cube 核和 48 个向量核。
- **Cube 核**：输出按 128 行 × 256 列切成块（下文把 128 行称为一个行块），各块在 24 个 Cube 核之间
  轮转分配。每个 Cube 核把算出的块写进工作区里属于自己的两个槽位（双缓冲，每个槽位 128 × 256 个
  bf16）。Fixpipe 把 fp32 的累加结果舍入成 bf16 之后才交给向量核。
- **矩阵乘的流水**（`block_mmad_stream.hpp`）：一个块沿 K 方向分成 256 宽的段，L1 里同时放 A 的两段和 B 的三段
  （每段 A 64 KiB、B 128 KiB，正好占满 512 KiB），B 比乘加提前两段装载，A 提前一段；一个核的各个块之间流水是连续的，
  算到一个块的末尾时已经在装下一个块的头几段，所以核在块与块之间不停顿。256 列分成两个 128 列的
  累加器，一块 A 从 GM 装进 L1 之后供两个累加器使用，每做一次乘加需要从 GM 搬入的数据量因此比
  两个 128 列的块少四分之一。
- **向量核**：每个 Cube 核的两个向量子核各处理一个块的 64 行。一个块的 256 列在片上缓冲里分成两个
  128 列的部分，各自按所在列做后处理。把块搬进片上缓冲之后立刻归还槽位，下一个块的矩阵乘与本块
  的后处理重叠。
- **后处理**按块所在的列分三种：门控列做 sigmoid；Q、K 的 head 做 RMSNorm 和 RoPE，每批 32 行，归约和旋转
  都在向量单元里完成，中间不取标量；V 的 head 不做处理。
- **NZ 格式的权重**：接口把 `weight` 声明为 `{ND, FRACTAL_NZ}` 两种格式，其余输入和输出的数据类型、格式各列两份
  相同的条目，与它对齐（同一个算子的各个条目按位置组成签名，所以各张量的列表必须一样长），构建因此为每个签名
  各生成一份内核。`weight` 在接口里必须保持在第 2 个输入的位置：框架按位置把张量的格式和接口里同位置的格式
  列表对照，并用那个位置的输入名报错，顺序错了会在 `GetWorkspaceSize` 里得到 `EZ1001`。tiling 读出权重实际的格式，
  写进 tiling 数据的 `weightNz`，内核在启动时按它选择读取方式（行数很少、走 `k_shift` 那几个形状的路径除外）。
  NZ 的排布即把权重看成 `[columns, K]` 后用 `torch_npu.npu_format_cast` 转出的结果：16 列为一个分形，同一个 K 块
  （16 个 K）的各个分形连续存放。这样一个块的每一段 K 在 GM 里是连续的整行分形，一次拷贝就能按 L1 的排布落下来，
  搬入比行优先的权重快（见「性能」）。
- **常驻方案**（`qkv_projection_rmsnorm_rope_gate_alltoall.cpp` 里的 `kResidentPlan`，默认关闭）：一次调用的全部分块
  槽位能同时放进窗口时，把行分成最多 4 个分块，全部留在窗口里。每个向量核写完某个分块里自己负责的部分就
  立刻宣告这个分块，并在处理后面各个行块的间隙，把对端已经发来的分块从窗口拷进输出。这样除最后一个分块外，
  拷出都与矩阵乘重叠（见「窗口分块」和「握手」）。放不下时仍逐块处理。它只在 NZ 权重下让调用变短，并且目前只在
  算子级验证过，所以在整模型和跨主机的运行通过之前默认关闭。
- 工作区大小是「高阶 API 工作区 + 24 × 2 × 128 × 256 × 2 字节」，后一项是 3 MiB。
- `k_shift` 改变 K 方向访问顺序的那几个小行数的形状（见「精度」）仍走原来的做法：128 列的块，L1 里
  一次放一个块的 K 段。

#### A5

A5 使用最多 32 个 Cube 核，每块 256 行 × 128 列，每个向量子核处理 128 行。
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

常驻方案用于不分块也放得下的形状：每 rank 2606 行、16 个 rank 时需要 `16 × 2688 × 1280 ≈ 55 MiB`。行被分成
4 个分块（这里是 6、6、6、3 个行块），各分块的槽位在窗口里前后相接：

```text
[数据令牌区][消费令牌区][第 0 块的槽位：每个源 rank 一块][第 1 块的槽位]…[空闲][末尾 4 KB 不使用]
```

每个分块的槽位布局与逐块处理时相同，只是行数是这一个分块的行数。因为各分块的数据在整次调用期间都留在
窗口里，一次调用占用的窗口比逐块处理时大，所以只有放得下的形状才用它。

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
  窗口初始化失败、rank 数与 `world_size` 不一致，或在 64 个分块内仍无法完成交换时，`chunk_count_` 为 0。
  此时 A5 调用 `AscendC::Trap()` 触发设备异常。A3 沿用原有逻辑，将 `comm_` 置为 `false`、`rank_` 置为 0，
  仅写出属于 rank 0 的本地 Q/K/V 分片。调用方不能将该部分输出用作完整的 AllToAll 结果。

**常驻方案下的握手。** 各分块的数据在整次调用里都留在窗口里，不需要逐块确认槽位可以复用，所以上面这组
步骤不再按分块执行，改为：

```text
每个向量核：某个分块里自己负责的行块全部写完、本核的 MTE3 流水排空之后，向各对端写入这个分块的数据令牌。
每个向量核：轮到处理对端 s（按向量核的序号分配）发来的数据。在两个行块之间查看 s 的全部数据令牌，
          某个分块一到就把它属于自己的那一份拷进输出（各向量核平分一个分块的拷出单元），每次最多拷 4 个
          单元；自己负责的部分拷完，就向各对端写入这个分块的消费令牌。
所有行块处理完之后，每个向量核把对端 s 剩下的分块拷完。
最后等到每个对端的每个向量核都写来最后一个分块的消费令牌。
```

- **数据令牌按「至少到第几块」判断**。一个向量核只有一个数据令牌块，后面的分块会覆盖前面的。查看的一方
  如果在两个分块之间没有轮询到，令牌块里已经是更靠后的分块，所以令牌里的分块序号不小于要找的分块、种类相同、
  标签相同，就算这个分块已经到达；对端是按顺序宣告的，更靠后的分块到了，前面的分块自然也到了。
- **消费令牌按分块发出**，但只在最后检查最后一个分块的：一个向量核只有拷完对端前面的各个分块，才会拷它最后
  一个分块并发出相应的消费令牌，所以各对端的最后一个分块的消费令牌到齐，就说明本 rank 的数据已经全部被读走。
- 拷出穿插在两个行块之间。行优先的权重下，这样做没有让调用变快（见「性能」）；NZ 权重下有收益。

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

48 卡模型的形状（一台机器上的 16 rank，每 rank 2606 行，48 个 Q head、16 个 KV head；每次调用前同步各 rank，
30 次迭代）。「每次调用」一列是「各 rank 平均耗时的平均 / 各 rank 中位耗时的中位数」，含算子的下发开销；

| 做法 | 每次调用 | 内核（rank 0，35 次调用） | `aic_mac_ratio` | `aic_mte2_ratio` |
|---|---|---|---|---|
| 未融合的路径（投影算子、转置、拼接、切片、all-to-all） | 2.31 ms（msprof 采集时 rank 0 的平均值） | 投影算子 1516 µs | 0.70 | 0.96 |
| 本算子，128 行 × 128 列的块 | 1.866 / 1.821 ms | — | — | — |
| 本算子，128 行 × 256 列的连续流水，L1 里 A、B 各两段 | 1.542 / 1.501 ms | 1383 µs | 0.83 | 0.94 |
| 同上，L1 里 A 两段、B 三段（默认） | 1.505 / 1.475 ms | 1353 µs | 0.84 | 0.97 |
| 同上，权重为 NZ 格式 | 1.412 / 1.391 ms | 1269 µs | 0.87 | 0.87 |
| 参考：torch 的 `matmul(x, w.t())`，权重行优先 | 1.171 ms | 1175 µs | 0.85 | 0.86 |
| 参考：torch 的 `linear(x, w_nz)`，权重 NZ | 1.150 ms | 1149 µs | 0.86 | 0.74 |

「每次调用」不能直接和 torch 的参考值比：参考值是连续下发 30 次得到的，下发延迟被隐藏；本算子的测试每次调用前
先做 barrier，流是空的，把算子的下发路径（约 120 到 150 µs）和各 rank 起步先后不齐都算了进去（同一次 profile
里，连续调用的内核是 1355 到 1373 µs，barrier 之后的内核是 1400 到 1550 µs）。模型里按下发顺序执行，48 卡的
profile 里本算子的内核前只有约 1 µs 的空隙，所以要和 matmul 比较的是内核时长。

换成与 torch 的参考值相同的测法（两次事件之间连续下发 30 次，取各 rank 平均耗时的平均）：

| 做法 | 连续下发 |
|---|---|
| 本算子，行优先权重 | 1.379 ms |
| 本算子，行优先权重，常驻方案 | 1.378 / 1.392 ms（两次） |
| 本算子，NZ 权重 | 1.275 ms |
| 本算子，NZ 权重，常驻方案 | 1.213 / 1.216 ms（两次） |
| 本算子，接口按格式自动选择（2026-12-25，常驻方案关闭） | 行优先 1.365 ms，NZ 1.272 ms |
| 参考：torch 的 `matmul(x, w.t())`，权重行优先 | 1.171 ms |
| 参考：torch 的 `linear(x, w_nz)`，权重 NZ | 1.150 ms |

- **矩阵乘这一段和 torch 的 matmul 持平**：内核里 Cube 活跃的时间是 1131 µs（行优先权重）或 1078 µs（NZ 权重），
  torch 的 MatMulV3 是 1112 到 1126 µs。本算子的内核比 MatMulV3 多出的时间（行优先 180 µs，NZ 120 µs）全部是
  Cube 结束之后的 all-to-all 收尾：222 µs（行优先）或 191 µs（NZ）。
- 连续流水让乘加达到了理论时间（每个 Cube 核约 0.95 ms）。行优先的权重每次只能搬一个输出列的 512 字节，折合每个
  Cube 核约 159 GB/s，搬入引擎的占用率是 0.97，矩阵乘这一段受搬入限制。
- NZ 格式下权重的搬入折合约 197 GB/s，搬入的繁忙时间降到约 936 µs。此时 Cube 活跃时间里仍有约 130 µs 不在做
  乘加。给 Cube 的各个等待点计周期数，等搬入、等 L1 到 L0 的拷贝、等乘加槽位、等回写的时间都接近 0。按更细的
  打点，标量线程在一步 K（两个 128 列的累加器）里花的时间约为：下发 B 的两组 L1 到 L0 的拷贝 183 ns，下发 A 的
  拷贝 60 ns，下发乘加 27 ns，合计超过乘加本身在这一步里占用的约 272 ns。据此试过把这些拷贝每一步都要重新计算
  的布局和参数改成每个块只算一次，循环里只下发参数固定的 LoadData 指令：结果逐位不变，但耗时没有变化（行优先
  1.379 → 1.378 ms，NZ 1.275 → 1.269 ms）。所以标量线程的这部分时间并不是矩阵乘段的限制因素，这约 130 µs 的
  去向仍没有定位；这处改动没有保留。
- 参照 LaserAttention（48 卡 profile 里 `aic_mac_ratio` 0.958）：它的 K 只有 128，一个 128×128×128 的块一次装完，
  Q 驻留在 L1 里供多个 KV 块使用，操作数在 GM 里按连续的块存放，所以它的搬入占比只有 0.78、L1 到 L0 只有 0.51。
  本算子的 K 是 6144，128 行 × 256 列的块已经占满 L0C（128 KiB），每搬入一个字节能做的乘加无法再明显增加。
- Cube 结束之后的收尾由四部分组成：最后一个行块的块在矩阵乘的最后才产出，要做完它的后处理；等所有对端的
  数据令牌；把对端写在窗口里的数据拷进 q/k/v（每 rank 约 50 MB）；最后做一次 consumed 令牌的同步，保证任何对端
  返回之前所有 rank 都已读完它的窗口。
- 常驻方案把除最后一个分块以外的拷出挪到了矩阵乘期间。NZ 权重下，连续下发的耗时少约 60 µs，与 torch 的
  `linear(x, w_nz)` 相差约 65 µs。行优先权重下耗时没有变化（两次测量相差不超过 13 µs，在两次测量之间的波动
  范围内）；一个没有验证过的解释是，行优先权重时搬入引擎已接近占满（0.97），矩阵乘期间进行的拷出与它争用带宽，
  抵消了收尾缩短的时间。
- 另一个方向（K 段 128、L1 里放四级）更慢（1.911 / 1.853 ms）：每次搬的是 256 字节的段，搬入折合约 119 GB/s。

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
| 窗口的大小在算子之外决定 | 单次放不下全部数据时，内核会尝试分块交换。若无法在 64 个分块内完成交换，A5 触发设备异常，A3 只写出部分 Q/K/V |
| 对端不启动时一直等待 | 等待不设上限，靠流超时暴露 |
| 使用窗口的算子在同一个通信域上必须依次执行 | 它们共用一块窗口 |
| 模型内的 profile 里耗时明显高于算子级测量 | 各 rank 到达本算子的时刻不一致时，先到的 rank 在第一个握手处等待，等待的时间计入本算子 |
| NZ 的权重必须以 `FRACTAL_NZ` 传给算子 | 张量的格式标成 ND 时（`EXEC_NPU_CMD` 的默认做法，见「aclnn 接口」），算子按行优先读取它的字节，结果错误且不报错 |
| 接口支持 NZ 之后只做过算子级的验证 | 2026-12-25 在一台机器的 16 个 rank（每 rank 2606 行，行优先和 NZ 两种权重）和 2 个 rank（2606 行）上核对了输出；整模型运行、跨主机的 32 个 rank 和仓库里的 pytest 用例还没有用新的接口跑过 |
| 常驻方案只做过算子级的验证 | 2026-12-25 在一台机器的 16 个 rank（每 rank 2606 行）和 2 个 rank（每 rank 15555 行、4096 行）上核对了输出、重复调用和各 rank 错峰启动；整模型运行、跨主机的 32 个 rank 和仓库里的 pytest 用例还没有用带常驻方案的代码跑过。2026-12-26 打开常驻方案核对了 2 个 rank 的 640、768、1152、2606、15555 行和 16 个 rank 的 2606 行：输出与关闭常驻方案时相同，重复调用稳定。其中 640 和 768 行对应「按 4 个分块向上取整后多出一个空分块」的行块数，2606 行对应「拷出单元数少于向量核数、部分向量核分到空范围」的情形 |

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
