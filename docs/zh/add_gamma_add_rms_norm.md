# AddGammaAddRmsNorm 算子设计文档

| 项 | 内容 |
|---|---|
| 算子名 | `AddGammaAddRmsNorm` |
| 代码位置 | `xllm_ops/add_gamma_add_rms_norm/` |
| 目标硬件 | Ascend A3（`ascend910_93`），已在 A3-99（8 × Ascend NPU）上验证 |
| CANN | 9.2.2（`cann:9.2.1-950` 系列容器同样可用） |
| 融合来源 | `Add(x1, x2, x3)` + `GammaAddRmsNorm(sum, gamma)` 两个连续算子 |
| 版本 | v1.1（2026-12-04，五模式版：NORMAL/SPLIT_D/SINGLE_N/MERGE_N/MULTI_N） |

---

## 1. 背景与融合动机

### 1.1 原始链路

Qwen3.5 decode 路径中，每层在 attention/MoE 之后有一段固定链路：

```
... → Add(x1, x2) → GammaAddRmsNorm(x, gamma) → (下一层)
```

其中 `Add` 在 profiling 中单次约 5.98 µs（12 step × 40 层共 480 次，占墙钟约 1.40%），且与紧随其后的 GRN **严格串行、gap ≈ 0**，与其它流只重叠 1.4%。两者之间存在一次完整的 tensor 落 GM 再读回：

```
Add:  read x1,x2 (GM) → write x (GM)
GRN:  read x (GM)    → write y, rstd, x (GM)
```

融合后省掉：一次 kernel 下发、一次 x 的 GM 写、一次 x 的 GM 读。

### 1.2 业务场景扩展

实际模型里这一段是三项相加（残差 + attention 输出 + MoE 输出），因此融合算子在语义上直接接收 `x1, x2, x3` 三个输入，而不是让调用方先算 `x1+x2` 再调 GRN。融合后的完整语义：

```
x    = x1 + x2 + x3
rstd = 1 / sqrt(mean(x², gamma 维) + eps)
y    = x * rstd * (gamma + (addGammaOffset ? 1 : 0))
```

`x` 同时作为输出返回，供下一层残差复用。

### 1.3 融合边界约束（重要）

profile 中该 `Add` 之前还有一个 `Mul`（`(16,2048) × (16,1)`），属于 MoE 算子本体，原始设计依赖其后的集合通信来掩盖该 `Mul` 的开销。因此：

- **`Mul` 及其前驱不得并入本算子**，否则会破坏通信重叠；
- 可融合范围严格限定为 `Add(x1,x2,x3) + GammaAddRmsNorm`；
- 本算子只接受已经算好的三路张量，不承担 MoE 侧任何计算。

---

## 2. 算子语义与接口

### 2.1 数学定义

设 `x1, x2, x3` 形状为 `S`，`gamma` 形状为 `S` 的末尾 `k` 维，`dims` 为 `gamma` 覆盖的维度集合：

```
x    = x1 + x2 + x3
var  = mean(x², dims)          # 在 gamma 覆盖的维度上求均值
rstd = rsqrt(var + eps)
y    = x * rstd * (gamma + offset)，offset = addGammaOffset ? 1.0 : 0.0
```

输出：

| 输出 | 形状 | dtype | 说明 |
|---|---|---|---|
| `y` | 同 `x1` | 同 `x1` | 归一化并乘 gamma 后的结果 |
| `rstd` | 同 `x1`，但 gamma 覆盖的维度置 1 | `float32` | 倒数标准差 |
| `x` | 同 `x1` | 同 `x1` | 三路和，供下游残差使用 |

### 2.2 属性

| 属性 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `epsilon` | float | `1e-6` | 防除零，要求 ≥ 0 |
| `addGammaOffset` | bool | `false` | 是否在 kernel 内做 Gemma 风格 `gamma + 1` |

`gamma + 1` 放在 kernel 内做，避免调用方额外下发一个 `Adds` 算子。

### 2.3 dtype 支持

`x1/x2/x3/gamma/y/x` 六者 dtype 必须一致，支持 `FLOAT16 / BFLOAT16 / FLOAT`；`rstd` 恒为 `FLOAT`。def 中三组 dtype 按 `[fp16, fp32, bf16]` 排列；tiling key 为 `dtypeKey * 10 + modeKey`，取值覆盖 `10–14 / 20–23 / 30–34`（fp32 无 MULTI_N）。

### 2.4 形状约束

- `x1` 维度范围 `[1, 8]`，不允许空 tensor；
- `x2`、`x3`、`y`、`x` 形状必须与 `x1` 完全一致；
- `gamma` 维度 `[1, rank(x1)]`，且必须逐维等于 `x1` 的**末尾** `k` 维；
- `rstd` 维度数等于 `x1`，末尾 `k` 维必须为 1；
- `num_col` 无上限：`num_col > ub_factor` 时自动走 SPLIT_D（按列切块 + 两遍），其余场景整行驻留 UB。

### 2.5 aclnn 两段式接口

```c
aclnnStatus aclnnAddGammaAddRmsNormGetWorkspaceSize(
    const aclTensor* x1, const aclTensor* x2, const aclTensor* x3,
    const aclTensor* gamma, double epsilon, bool addGammaOffset,
    aclTensor* yOut, aclTensor* rstdOut, aclTensor* xOut,
    uint64_t* workspaceSize, aclOpExecutor** executor);

aclnnStatus aclnnAddGammaAddRmsNorm(
    void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream);
```

workspace：用户区 256 B（预留，当前 kernel 未使用）+ 系统区 16 MB。

PyTorch 侧封装（`test/python_test/RegisterOps.cpp` + `custom_ops.py`）：

```python
custom_ops.add_gamma_add_rms_norm_npu(x1, x2, x3, gamma, eps=1e-6, add_gamma_offset=False)
# -> (y, rstd, x)
```

---

## 3. Tiling 设计

### 3.1 tiling key

```
tilingKey = dtypeKey * 10 + modeKey
dtypeKey: FP16=1, FP32=2, BF16=3
modeKey:  NORMAL=0, SPLIT_D=1, MERGE_N=2, SINGLE_N=3, MULTI_N=4
```

五个模式完整继承自 `gamma_add_rms_norm`，选择顺序即优先级：

| 条件 | 模式 | key（fp16/fp32/bf16） | 说明 |
|---|---|---|---|
| `num_col > ub_factor` | SPLIT_D | 11 / 21 / 31 | 按列切块；先算全行平方和，再第二遍算 y |
| 否则 `block_factor == 1` | SINGLE_N | 13 / 23 / 33 | 一核一行：单核把整行处理完，避免多核竞争 |
| 否则 `num_col_align ≤ 2000` | MERGE_N | 12 / 22 / 32 | 小 N 多行合并，一次搬运多行 |
| 否则 `fp16 && num_col == num_col_align` | MULTI_N | 14 / — / — | fp16 对齐场景，多行重复模式 |
| 其余 | NORMAL | 10 / 20 / 30 | 按行切核的整行 kernel |

MULTI_N 只在 fp16 下选择（与 gamma 原算子一致）；bf16 的 `34` 分支存在但当前 tiling 不会选中。

### 3.2 tiling data

| 字段 | 含义 | 计算方式 |
|---|---|---|
| `num_row` | 展平行数 | `prod(x1.shape[:rank-k])` |
| `num_col` | 每行元素数 | `prod(gamma.shape)` |
| `num_col_align` | 行内 32B 对齐元素数 | `ceil(num_col / dataPerBlock) * dataPerBlock`（fp32 为 8，16bit 为 16） |
| `block_factor` / `last_block_factor` | 每核行数 / 末核行数 | `ceil(num_row / numCore)`；末核 `num_row - block_factor*(useCoreNum-1)` |
| `row_factor` / `ub_factor` | 外层迭代行数 / 单次 UB 列数 | 随模式变化：NORMAL 64 / 12288(10240)；MERGE_N/MULTI_N 按 UB 预算反推；SPLIT_D 用 `UB_FACTOR_*_CUTD` 再切 |
| `row_loop` / `last_block_row_loop` | 各核外层循环次数 | `ceil(block_factor / row_factor)` |
| `row_tail` / `last_block_row_tail` | 各核末组行数 | `block_factor - (row_loop-1)*row_factor` |
| `mul_loop_fp32/tail_fp32/dst_rep_stride_fp32` | MERGE_N 的 fp32 行复制参数 | 由 `num_col_align` 推出，供 `repeatByRow` 使用 |
| `mul_loop_fp16/tail_fp16/dst_rep_stride_fp16` | MERGE_N 的 fp16 行复制参数 | 同上 |
| `is_performance` | 是否命中性能优化条件 | 仅 910B、2D/3D x + 1D gamma、`num_col ≤ 5120`、`rows ≤ 512`、16bit |
| `epsilon` | 防除零 | 属性透传 |
| `avg_factor` | 均值系数 | `1.0 / num_col` |
| `add_gamma_offset` | 是否 +1 | 属性转 0/1 |

### 3.3 切核策略

```
blockFactor = ceil(numRow / numCore)
useCoreNum  = ceil(numRow / blockFactor)
BlockDim    = useCoreNum
```

核内再按 `row_factor` 行一组做外层循环，最后一组取尾行数。decode 场景 `numRow = batch`（16/32/64/256），行数远小于核数时 `block_factor == 1`，自动切到 SINGLE_N（单核内按 `row_factor` 流水处理本行）；`num_col > ub_factor` 时切到 SPLIT_D，不再报错。

MERGE_N 的 `row_factor` 由 UB 预算反推：`ubSize / (numColAlign * weight + 260)`，fp32 的 weight 取 24、其余取 18；MULTI_N 为 `(ubSize - 256 - numColAlign*2) / (numColAlign*16 + 64)`，若算出 0 则回退 NORMAL。

---

## 4. Kernel 设计

### 4.1 总体结构

入口 `add_gamma_add_rms_norm.cpp` 按 tiling key 分发到 5 个 kernel 类：

| 模式 | kernel 类 | 头文件 |
|---|---|---|
| NORMAL | `KernelAddGammaAddRmsNorm` | `add_gamma_add_rms_norm.h` |
| SPLIT_D | `KernelAddGammaAddRmsNormSplitD` | `add_gamma_add_rms_norm_split_d.h` |
| MERGE_N | `KernelAddGammaAddRmsNormMergeN` | `add_gamma_add_rms_norm_merge_n.h` |
| SINGLE_N | `KernelAddGammaAddRmsNormSingleN` | `add_gamma_add_rms_norm_single_n.h` |
| MULTI_N | `KernelAddGammaAddRmsNormMultiN` | `add_gamma_add_rms_norm_multi_n.h` |

所有 kernel 的 `Init` 都接收 `(x1, x2, x3, gamma, y, rstd, x, workspace, tiling)`，第三路输入统一为 `x3Gm`。NORMAL 的结构：

```
Init
 ├─ 设置 GM buffer（按 block_factor 偏移，只覆盖本核负责的行）
 ├─ 分配队列：inQueueX(x1)、inQueueX3(x3)、inQueueGamma、outQueueY、outQueueRstd
 └─ 分配 TBuf：xFp32Buf(仅16bit)、sqxBuf、reduceFp32Buf

Process
 ├─ CopyInGamma → 如需 offset 则处理 gamma
 └─ for 每个 rowFactor 行组:
       SubProcess
         ├─ for 组内每行:
         │    CopyIn   (x1, x2, x3 → 求和 → 写 x 输出 → 16bit 转 fp32)
         │    Compute  (平方 → 均值 → +eps → sqrt → 取倒数 → rstd 标量 → ×rstd → ×gamma)
         │    CopyOutY
         └─ CopyOutRstd
```

### 4.2 五种模式下的 x3 处理

x3 是最小的改动面：不新增常驻 UB 缓冲，按模式复用已释放的队列槽位。

| 模式 | x3 进入方式 | 复用缓冲 |
|---|---|---|
| NORMAL | 独立 `inQueueX3`（32B 对齐） | `inQueueX3` |
| SPLIT_D 第一遍 | 在 x1/x2 释放后从 `inQueueX` 取 x3，累加进 fp32 中间量 | `inQueueX` / `sqxBuf` |
| SINGLE_N | 在第一次 Add 后拷入 x2 的 local，再 Add | `x2Local` |
| MERGE_N / MULTI_N | x1/x2 释放后申请同一队列槽位 | `inQueueX` |

### 4.3 三种 dtype 的数据通路（NORMAL / SINGLE_N / MERGE_N）

| dtype | 加法 | 统计 | 归一化与乘 gamma | 输出 cast |
|---|---|---|---|---|
| fp16 | `Add` (half) 两次 | cast 到 fp32 后平方/规约 | fp32 乘 rstd → cast half → 用 half gamma 做 `Mul` | 1 次（normalized） |
| fp32 | `Add` (float) 两次 | fp32 | fp32 | 无 |
| bf16 | cast 到 fp32 后两次 `Add` | **直接用 fp32 累加和** | **全程 fp32**，gamma 与 `+1` 都在 fp32 | **仅末尾 1 次** |

fp16 保留原生 half 向量算术（dav_c220 上 half 有原生的 `Add/Mul/Adds`），与历史 kernel 行为逐 bit 一致；bf16 因硬件无原生向量算术，采用「一次载入 cast → 全 fp32 → 一次输出 cast」。

### 4.4 bf16 全 fp32 通路（关键设计）

dav_c220 的 AscendC `Mul/Adds/Muls/Add` 在头文件里对 bf16 做了 `static_assert`，只允许 `half/float/int16_t/int32_t`，因此 bf16 的数学**必须**先 cast 到 fp32。本算子的约束是：**中间不回流、不重复 cast**。

```
x1 --cast--> fp32 ┐
x2 --cast--> fp32 ├─ Add --> fp32 acc ──(一次 RINT)──> x 输出(bf16)
x3 --cast--> fp32 ┘                 │
                                    ├─ Mul(acc,acc) → Muls(avg) → ReduceSum → +eps → Sqrt → Div → rstd(fp32)
                                    ├─ Muls(acc, rstd)
                                    └─ × gamma_fp32(+1) ──(一次 RINT)──> y 输出(bf16)
```

与旧实现的差别：

| 环节 | 旧行为（HEAD gamma） | v1.0 |
|---|---|---|
| 统计输入 | 把 `x1+x2` 舍入回 bf16 后再转 fp32 | 直接用 fp32 累加和 |
| 归一化值 | 舍入 bf16 再转回 fp32 | 保持 fp32 |
| `gamma + 1` | 舍入 bf16 | fp32 内相加 |
| y 的 cast 次数 | 3 次 | 1 次 |

带来的直接结果：NORMAL/SINGLE_N/MERGE_N 下 `y` 与 `rstd` 对纯 fp32 参考实现**误差为 0**（见测试报告）。SPLIT_D 例外：第二遍算 y 时从 GM 读回的是已按输出契约落盘的 bf16 `x`，与 fp32 参考最多差 2 ulp（原 gamma 算子同样如此，见 §5）。

### 4.5 UB 布局与对齐

- `inQueueX`：`ubFactor * sizeof(T)`，一行一块；
- `inQueueX3`：仅 NORMAL 使用，`numColAlign * sizeof(T)`，按 32B 对齐；其余模式复用 4.2 表中列出的缓冲；
- 16bit 路径额外用 `xFp32Buf`（`ubFactor * 4B`）存 fp32 累加和，`sqxBuf` 复用为 fp32 临时（gamma 转 fp32 也落在 `sqxBuf`）；
- `rstd` 先在 UB 中按 `rowFactor` 累积，再整块 `DataCopyCustom<float>` 写出；
- 非 32B 对齐的尾块由 `DataCopyCustom` 统一处理（A3 走 `DataCopyPad`，其它 SoC 走补齐+回写）。

### 4.6 同步设计

- NORMAL 的 x3 用独立的 `inQueueX3`，`EnQue/DeQue` 保证 MTE2 与 V 的依赖；其余模式的 x3 走复用缓冲，同样用 EnQue/DeQue 保序；
- 每行内 `PipeBarrier<PIPE_V>` 串起 cast/add/mul 链；
- `rstd` 标量从 UB 取回标量寄存器时使用 `V_S` / `S_V` 事件对；
- `x` 输出：`CopyIn` 内把结果 `EnQue` 到 `outQueueY` 后立即 `DeQue` 搬出，队列的 EnQue/DeQue 建立 V→MTE3 依赖；
- `y` 输出：`Compute` 末尾 `V_MTE2` 事件确保向量链执行完、输入 buffer 可被下一行复用，再由 `CopyOutY` 的 `DeQue` 建立 V→MTE3 依赖；
- `ReduceSumCustom` 需要 256 B 的工作区，由 `reduceFp32Buf`（`NUM_PER_REP_FP32 * sizeof(float)`）提供，规约结果留在 `sqx[0]`。

### 4.7 与 gamma 原算子的代码复用

kernel 采用「复制 + 扩展」策略：`add_gamma_add_rms_norm_base.h` 与 `gamma_add_rms_norm_base.h` 逐字节相同（仅 include guard 改名），公共常量、`DataCopyCustom`、`ReduceSumCustom`、`repeatByRow` 等全部保留；5 个模式 kernel 分别从 gamma 对应模式复制，模板参数保留 `MODE`，只把两路相加扩展成三路相加，独立演进，不改动原算子。

---

## 5. 数值契约

| dtype | 加法 | 统计量 | 归一化 | gamma | 输出 |
|---|---|---|---|---|---|
| fp16 | 原生 half 算术 | `(x_half).float()` 的平方均值 | `(x_float*rstd).half()`，随后 gamma 乘法在 half 上完成 | `gamma+1` 在 half 上做 | 归一化处 1 次 half 舍入 |
| bf16 | fp32 累加 | fp32 累加和 | fp32 | fp32（含 +1） | 仅 1 次 bf16 舍入 |
| fp32 | fp32 | fp32 | fp32 | fp32 | 无 |

设计取舍：

- fp16 不改动数值路径，保证与历史结果 bit-identical，避免下游回归；
- bf16 以「更高精度」为新契约：中间不落 bf16，统计量建立在真实 fp32 和上；
- 调用方若按旧 GRN 的 bf16 双重舍入值做对拍，需要同步更新期望值。

唯一的例外是 bf16 SPLIT_D：第一遍写出 bf16 `x`，第二遍算 y 时复用该 bf16 值，因此 y 相对纯 fp32 参考最多差 2 ulp（相对误差 ≤ 2⁻⁸ ≈ 0.39%）。rstd 仍基于 fp32 累加和计算，误差在 fp32 量级；原 `gamma_add_rms_norm` 的 SPLIT_D 行为相同，测试对该形状按 `1e-2` 容差验收。

---

## 6. 性能设计

融合收益来自三处：

1. **少一次 kernel 下发**（Add 单次 5.98 µs 量级，含调度与搬运）；
2. **少一次 x 的 GM 往返**（写 + 读）；
3. **省掉中间 tensor 的分配/同步**。

实测（bf16，hidden 2048，2026-12-04 在 A3-99 `wjh_x3_build` 容器，单位 µs）：

| rows | Add + GRN 两次调用 | 融合算子 | 节省 |
|---|---|---|---|
| 16 | 34.858 | 26.012 | 8.845（25.4%） |
| 32 | 35.337 | 26.285 | 9.051（25.6%） |
| 64 | 34.877 | 26.086 | 8.791（25.2%） |
| 256 | 28.107 | 19.894 | 8.213（29.2%） |

引入五模式后，decode 小 batch（`block_factor == 1`）走 SINGLE_N，rows=256 从原先 NORMAL 的 ~35 µs 降到 ~28 µs，融合算子降到 ~20 µs；其余行数的收益主要来自少一次 kernel 下发与 x 的 GM 往返。该机器为共享 A3-99，跨时段测量会漂移，绝对值以同一次对照为准。

---

## 7. 编译与部署

```bash
# 容器内，仓库根目录（新版 build.sh 用 --ops/--soc，旧的 -n/-c 会直接空跑退出）
bash build.sh --pkg --ops="add_gamma_add_rms_norm;gamma_add_rms_norm" --soc="ascend910_93"

# 安装新包（否则 vendor 里的 kernel 仍是上一次的）
./build_out/cann-ops-xllm-custom_linux-aarch64.run --quiet --nox11 --force

# 使能
source /usr/local/Ascend/cann-9.2.2/opp/vendors/custom_xllm_math/bin/set_env.bash
```

注意事项：

- `build/binary` 是增量产物，kernel 源码改动后必须 `mv build/binary build/binary_prev_<tag>` 再构建，否则 `.o` 不会重编；
- 只构建单个算子会导致 vendor 包中其余自定义算子丢失，正式出包必须把同 vendor 的所有算子一起构建；
- `build.sh` 末尾因 ops-transformer 子模块未初始化返回非 0，属已知无害，成功标志是 `SUCCESS` + `post-install: write config.ini`。

---

## 8. 已知限制与后续工作

| 限制 | 影响 | 后续 |
|---|---|---|
| bf16 SPLIT_D 的 y 最多差 2 ulp | 超大 `num_col`（>12096）的 bf16 场景 | 如需要可加 fp32 workspace 保存中间和，代价是第二遍多读一次 |
| bf16 无 MULTI_N | `num_col ≤ 5120` 的 bf16 走 MERGE_N/NORMAL，仍能多行合并 | 与 gamma 原算子一致，暂无需求 |
| workspace 未使用 | 无功能影响 | 若将来加跨核规约再启用 |
| 未接图模式 | 目前通过 torch_npu 单算子调用 | 需补 `op_host` 的 shape/dtype 推导注册（已有）与 GE 融合规则 |
| 仅 A3 验证 | def 中同时声明了 ascend910b | A2 需重新验证 UB 大小与对齐分支 |
| `is_performance` 仅 910B 生效 | A3 上恒为 0，MERGE_N 的 `repeatByRow` 走通用路径 | A3 是否需要该优化待实测 |

---

## 9. 文件清单

| 文件 | 作用 |
|---|---|
| `op_host/add_gamma_add_rms_norm_def.cpp` | 算子原型：4 入 3 出、3 dtype、2 属性、AICore 配置 |
| `op_host/add_gamma_add_rms_norm_infershape.cpp` | `y/x` 同 x1，`rstd` 末尾 gamma 维置 1；dtype 推导 |
| `op_host/add_gamma_add_rms_norm_tiling.cpp/.h` | 形状校验、切核、五模式选择、ub/row factor、tiling key |
| `op_host/op_api/aclnn_*.cpp/.h` | 两段式 aclnn 接口与 workspace 计算 |
| `op_kernel/add_gamma_add_rms_norm.cpp` | kernel 入口，按 tiling key（15 个）分发 dtype × 模式 |
| `op_kernel/add_gamma_add_rms_norm.h` | NORMAL kernel：三路加、RMSNorm、gamma、单次 cast |
| `op_kernel/add_gamma_add_rms_norm_split_d.h` | SPLIT_D kernel：按列切块两遍 |
| `op_kernel/add_gamma_add_rms_norm_single_n.h` | SINGLE_N kernel：一核一行 |
| `op_kernel/add_gamma_add_rms_norm_merge_n.h` | MERGE_N kernel：小 N 多行合并 |
| `op_kernel/add_gamma_add_rms_norm_multi_n.h` | MULTI_N kernel：fp16 多行重复模式 |
| `op_kernel/add_gamma_add_rms_norm_base.h` | 公共常量、`DataCopyCustom`、`ReduceSumCustom` 等 |
| `test/python_test/test_add_gamma_add_rms_norm.py` | 114 个 pytest case（19 形状 × 3 dtype × 2 offset） |
| `test/python_test/RegisterOps.cpp` / `custom_ops.py` | PyTorch 侧绑定与封装 |
