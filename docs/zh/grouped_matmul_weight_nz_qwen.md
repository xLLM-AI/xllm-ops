# GroupedMatmulWeightNzQwen 算子设计文档

| 项 | 内容 |
|---|---|
| 算子名 | `GroupedMatmulWeightNzQwen` |
| 代码位置 | `xllm_ops/grouped_matmul_weight_nz_qwen/` |
| 目标硬件 | Ascend A3（`ascend910_93`）/ Ascend A2（`ascend910b`） |
| CANN | 9.2.2 |
| 对标基线 | CANN `aclnnGroupedMatmulWeightNz`（`split_item=2 / group_type=0` 单 tensor 形态） |
| 版本 | v1.0（2026-12-11，双 tiling key：Qwen 专用 kernel + 基线回落 kernel） |

---

## 1. 背景与设计动机

### 1.1 原始链路

Qwen3.5 MoE decode 的 profiling 基线调用 `aclnnGroupedMatmulWeightNz`：

```text
x (bf16 ND) @ weight (bf16 FRACTAL_NZ, 按专家分组) → y (bf16 ND)
```

权重已按 NZ 排布，bf16、无 bias / 无量化 / 无 per-token scale，单 tensor 形态
（`split_item=2` 表示输出整块 `[M, N]` 按 group_list 行偏移写入，`group_type=0` 表示按 M 切分）。

### 1.2 目标与约束

- 在 profiling 基线 kernel 之上增加专用 kernel，获取性能收益；
- **所有场景只能有收益，不能有劣化**：覆盖不到的形状必须在算子内部严格回落基线 kernel；
- 保持与 `aclnnGroupedMatmulWeightNz` 一致的 aclnn 签名与参数语义，便于调用方直接替换。

---

## 2. 算子语义与接口

### 2.1 数学定义

设 `x` 为 `[M, K]`，`weight` 为 `[E, K, N]`（逻辑视图，物理为 FRACTAL_NZ），
`group_list` 长度 `G ≤ E`：

- `group_list_type = 0`：`group_list` 为累积行偏移（cumsum），专家 `g` 拥有行区间
  `[group_list[g-1], group_list[g])`（`g=0` 起点为 0）；
- `group_list_type = 1`：`group_list` 为每个专家的行数，顺序累加得到行区间。

```text
y[row_start(g) : row_end(g), :] = x[row_start(g) : row_end(g), :] @ weight[g, :, :]
```

输出 `y` 为 `[M, N]` bf16；Cube 内部 fp32 累加，fixpipe 直接输出 bf16。

### 2.2 输入输出与格式

| 张量 | dtype | 格式 | 形状与约束 |
|---|---|---|---|
| `x` | bf16 | ND | `[M, K]`，M > 0，K > 0，`K % 16 == 0`，K < 65536 |
| `weight` | bf16 | FRACTAL_NZ | 存储 `[E, N/16, K/16, 16, 16]`（最后两维必须为 16）；部分调用链暴露逻辑 `[E, K, N]` |
| `group_list` | int64 | ND | `[G]`，`1 ≤ G ≤ E` |
| `y` | bf16 | ND | `[M, N]`，N ≤ 10240 |

权重需由调用方预先转成 NZ（`torch_npu.npu_format_cast(w, 29)`），算子内部不做格式转换；
NZ 权重不会做 contiguous 处理。

### 2.3 属性

| 属性 | 类型 | 支持取值 | 说明 |
|---|---|---|---|
| `split_item` | int | 必须为 `2` | 输出整块 `[M, N]`，按 group_list 行偏移写入 |
| `group_type` | int | 必须为 `0` | 按 M 切分 |
| `group_list_type` | int | `0` 或 `1` | 0 = cumsum，1 = 每专家行数 |
| `act_type` | int | 必须为 `0` | 无激活 |

### 2.4 aclnn 两段式接口

```c
aclnnStatus aclnnGroupedMatmulWeightNzQwenGetWorkspaceSize(
    const aclTensor* x,
    const aclTensor* weight,
    const aclTensor* biasOptional,
    const aclTensor* scaleOptional,
    const aclTensor* offsetOptional,
    const aclTensor* antiquantScaleOptional,
    const aclTensor* antiquantOffsetOptional,
    const aclTensor* perTokenScaleOptional,
    const aclTensor* groupListOptional,
    int64_t splitItem,
    int64_t groupType,
    int64_t groupListType,
    int64_t actType,
    aclTensor* out,
    uint64_t* workspaceSize,
    aclOpExecutor** executor);

aclnnStatus aclnnGroupedMatmulWeightNzQwen(
    void* workspace, uint64_t workspaceSize,
    aclOpExecutor* executor, aclrtStream stream);
```

- 6 个可选输入（bias/scale/offset/antiquantScale/antiquantOffset/perTokenScale）
  必须全部传 `nullptr`，否则报 `ACLNN_ERR_PARAM_INVALID`；
- 输出 `out` 形状必须为 `[M, N]`；
- workspace：固定预留 16 MB 系统 workspace（`SYS_WORKSPACE_SIZE`）。

GE 原型（`op_def`）只声明 `x / weight / group_list` 三个输入和 `y` 一个输出：
空可选输入会被 GE 压实（声明 9 个输入、6 个为 null 时 kernel 侧 `GetInputsNum()==3`），
只声明真实输入可避免索引错位。

PyTorch 侧封装（`test/python_test/RegisterOps.cpp` + `custom_ops.py`）：

```python
y = custom_ops.grouped_matmul_weight_nz_qwen_npu(
    x, weight, group_list, group_list_type=0)
# x: (M, K) bf16 ND
# weight: NZ 打包后的权重（逻辑 (E, K, N) 经 npu_format_cast(w, 29) 得到）
# group_list: (G,) int64
# y: (M, N) bf16
```

---

## 3. Tiling 设计

### 3.1 tiling key

两套 kernel 按 tiling key 分别编译成独立 binary（`add_ops_tiling_keys TILING_KEYS 0 1`）：

| 条件 | tiling key | kernel | 说明 |
|---|---|---|---|
| `N % 16 == 0` 且 `N ≤ 10240` 且总 `M ≤ 5 * 128 = 640` | 1 | Qwen 专用 kernel | 覆盖形状，纯 Cube 简化任务映射 |
| 其余合法形状（如 N 非 16 对齐、M > 640） | 0 | 基线 kernel（`GROUPED_MATMUL::GMMProcess`） | 回落，保证不劣化 |

两个 key 在 kernel 入口都以显式分支出现：

```cpp
if (TILING_KEY_IS(0)) { /* 基线 kernel */ return; }
if (TILING_KEY_IS(1)) { /* Qwen kernel */ return; }
```

opc 通过扫描 kernel 源码中的 `TILING_KEY_IS(n)` 收集支持的 key 列表，缺失的 key 会被拒编；
每个 key 单独编译，`TILING_KEY_VAR` 为编译期常量，另一条分支不进入该 binary。
校验方式：`nm <op>.o | grep ' T '` 应能看到 `..._0` 和 `..._1` 两个内核符号，
json `kernelList` 应有两条；只有一个说明某个 key 未编出，对应形状运行时会找不到 kernel。

### 3.2 形状与参数校验

- `x`、`weight` 为 bf16，`group_list` 为 int64，`y` 为 bf16；
- `x` 必须为 2-D `[M>0, K>0]`；
- `weight` 为 5-D NZ `[E, N/16, K/16, 16, 16]` 或 3-D `[E, K, N]`，且 `weightK == x.K`；
- `K % 16 == 0` 且 `K < 65536`，`N > 0` 且 `N ≤ 10240`；
- `group_list` 为 1-D，长度 `≤ E`；
- 输出形状必须为 `[M, N]`；
- attr 必须为 `splitItem=2, groupType=0, groupListType∈{0,1}, actType=0`。

### 3.3 tiling data

`GMMTilingData` 同时承载两套 kernel 的参数，由 kernel 按 key 取用：

```text
GMMTilingData
├── gmmBaseParams : GMMBaseParams    // 基线 kernel 参数（groupNum/coreNum/singleX/singleWeight/singleY...）
├── gmmArray      : GMMArray         // mList/kList/nList（128 项，single 模式下仅 list[0] 有效）
├── mmTilingData  : TCubeTiling      // Cube 微切分
└── qwenParams    : GMMQwenExtParams // groupNum/coreNum/K/N/M/baseM/blockN/groupListType
```

### 3.4 切分参数推导

| 参数 | 推导方式 |
|---|---|
| `blockN` | Qwen kernel：在 `{128, 256}` 中选，用 `estActive = min(G, M)`、`estRows = ceil(M / estActive)` 估算 task 数，优先让波次最少，波次相同时取较窄列宽；`cand > N` 时跳过。基线回落：`min(AlignUp(N, 16), 256)`，N ≤ 256 时整条 N 一次算完 |
| `coreNum / BlockDim` | `min(maxCore, max(1, realTasks))`，按真实 task 数给，空转 block 不占核 |
| `baseK` | 由 L0B 双缓冲反推 `(l0bSize / 2) / (blockN * 2)`，16 对齐，夹到 `[16, K]` |
| `baseM` | 由 L0A 双缓冲反推 `(l0aSize / 2) / (baseK * 2)`，受 L0C 容量 `l0cSize / (blockN * 4)` 限制，16 对齐，夹到 `[16, 128]` |
| `stepKa / stepKb` | 按 L1 中 A/B 分区大小（A 区上限 256 KB，B 区取剩余）与双缓冲推导，取整到较小者的倍数，并受 `ceil(K / baseK)` 限制 |
| `TCubeTiling` | `dbL0C=1, stepM=1, stepN=1, depthA1=stepKa*2, depthB1=stepKb*2` |

调度模式统一 `SetScheduleMode(BATCH_MODE_SCHEDULE)`；两条 kernel 都使用
`WaitPreTaskEnd/SetNextTaskStart`，回落时也不会多出一次启动同步开销。

---

## 4. Kernel 设计

### 4.1 Qwen 专用 kernel（key 1，`GMMQwenCompute`）

- **纯 Cube（AIC-only）**，无 vector / epilogue，
  `KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY)`；
- **任务划分**：按 `(expert, mIdx, nIdx)` 生成 task。专家 `g` 行数由 `group_list` 解析
  （cumsum 取差值或直接取值），`mIdx ∈ [0, ceil(m_g / baseM))`，
  `nIdx ∈ [0, ceil(N / blockN))`；
- **核心映射**：`blockIdx` 按 `coreNum` 轮转领取 task，跨专家连续计数
  （`count = curCount % coreNum`）；尾块由 `curM = m_g - mIdx * baseM`、
  `curN = N - nIdx * blockN` 自然处理；
- **权重偏移**：NZ 专家步长为 `AlignUp16(K) * AlignUp16(N)`，tile 内列偏移
  `col * AlignUp16(K)`；
- **L2 cache 提示**：`blockDimM == 1`（每个专家只有一块 M，权重 tile 只读一次）时，
  对权重关闭 L2 cache（`CACHE_MODE_DISABLE`），避免挤占 L2；
- **计算**：`mm.SetOrgShape(m_g, N, K)` + `SetSingleShape(curM, curN, K)`，
  `SetTensorA(x[xOffset])`、`SetTensorB(weightGM)`，`IterateAll<true>(y[outBase], 0)`
  直接输出 bf16；
- Matmul 配置与 `moe_grouped_matmul` 共用一份：
  `doNorm=false + doMultiDataLoad=true + enUnitFlag`。

### 4.2 基线回落 kernel（key 0）

复用 `baseline/grouped_matmul_kernel.h` 的 `GROUPED_MATMUL::GMMProcess` / `GMMCompute`，
按 `singleWeight=1 / singleX=1 / singleY=1`、`groupType=0`、`groupListType` 原样传入，
把 x/weight/y 当作整块 tensor 按 `group_list` 行偏移切分。

编译时显式 `#undef` 所有量化 / 反量化宏（`GMM_ANTI_QUANT*`、`GMM_QUANT_*`），
确保 weight 不会被当作需要反量化的数据。

基线 kernel 的 `GetTensorAddr()` 原实现会把 GM_ADDR 当 tensor-list 地址数组解引用，
本算子 aclnn 传单 tensor，需直接返回裸指针，否则会触发 aicore exception（507015）。

---

## 5. 数值契约

- 输入 `x`、`weight` 为 bf16，输出 `y` 为 bf16；
- Cube 内部 fp32 累加，fixpipe 直接完成 bf16 截断输出，不做额外 cast；
- 与 CANN `aclnnGroupedMatmulWeightNz` 在相同输入下逐元素一致（实测最大绝对误差相同）；
- 相对 CPU fp32 golden，容差 `max abs err ≤ 5e-3`。

---

## 6. 性能

测试条件：Ascend910_93，CANN 9.2.2，bf16，graph replay（每次 graph 内 10 次调用，
replay 20 次取平均），4 轮交替顺序取最小值；对比基线为
`torch_npu.npu_grouped_matmul([x], [w_nz], group_list=gl, split_item=2, group_type=0, group_list_type=0)`。
单位 µs。

### 6.1 Qwen kernel 覆盖形状（29 组，全部正收益 +2.3% ~ +20.5%）

| case | K | N | active | M | new | cann | gain |
|---|---|---|---|---|---|---|---|
| k2048_n1024_m32_u8 | 2048 | 1024 | 8 | 32 | 31.68 | 36.14 | +12.3% |
| k2048_n1024_m32_u16 | 2048 | 1024 | 16 | 32 | 46.21 | 49.30 | +6.3% |
| k2048_n1024_m32_u32 | 2048 | 1024 | 32 | 32 | 80.33 | 83.32 | +3.6% |
| k2048_n1024_m128_u8 | 2048 | 1024 | 8 | 128 | 29.43 | 34.12 | +13.8% |
| k2048_n1024_m128_u16 | 2048 | 1024 | 16 | 128 | 45.35 | 48.93 | +7.3% |
| k2048_n1024_m128_u32 | 2048 | 1024 | 32 | 128 | 80.93 | 84.57 | +4.3% |
| k2048_n1024_m128_u64 | 2048 | 1024 | 64 | 128 | 151.72 | 155.30 | +2.3% |
| k2048_n1024_m256_u8 | 2048 | 1024 | 8 | 256 | 30.58 | 34.81 | +12.2% |
| k2048_n1024_m256_u16 | 2048 | 1024 | 16 | 256 | 45.88 | 48.97 | +6.3% |
| k2048_n1024_m256_u32 | 2048 | 1024 | 32 | 256 | 81.31 | 85.21 | +4.6% |
| k2048_n1024_m256_u64 | 2048 | 1024 | 64 | 256 | 149.44 | 154.49 | +3.3% |
| k2048_n1024_m512_u8 | 2048 | 1024 | 8 | 512 | 31.73 | 36.11 | +12.1% |
| k2048_n1024_m512_u16 | 2048 | 1024 | 16 | 512 | 46.26 | 49.93 | +7.4% |
| k2048_n1024_m512_u32 | 2048 | 1024 | 32 | 512 | 82.47 | 86.63 | +4.8% |
| k2048_n1024_m512_u64 | 2048 | 1024 | 64 | 512 | 154.49 | 158.69 | +2.6% |
| k512_n2048_m32_u8 | 512 | 2048 | 8 | 32 | 20.22 | 24.39 | +17.1% |
| k512_n2048_m32_u16 | 512 | 2048 | 16 | 32 | 25.70 | 31.09 | +17.3% |
| k512_n2048_m32_u32 | 512 | 2048 | 32 | 32 | 38.20 | 40.89 | +6.6% |
| k512_n2048_m128_u8 | 512 | 2048 | 8 | 128 | 20.94 | 24.08 | +13.0% |
| k512_n2048_m128_u16 | 512 | 2048 | 16 | 128 | 25.47 | 32.02 | +20.5% |
| k512_n2048_m128_u32 | 512 | 2048 | 32 | 128 | 38.48 | 44.88 | +14.3% |
| k512_n2048_m128_u64 | 512 | 2048 | 64 | 128 | 66.82 | 72.77 | +8.2% |
| k512_n2048_m256_u8 | 512 | 2048 | 8 | 256 | 21.34 | 24.10 | +11.4% |
| k512_n2048_m256_u16 | 512 | 2048 | 16 | 256 | 23.80 | 28.61 | +16.8% |
| k512_n2048_m256_u32 | 512 | 2048 | 32 | 256 | 39.23 | 45.28 | +13.4% |
| k512_n2048_m256_u64 | 512 | 2048 | 64 | 256 | 65.36 | 73.90 | +11.6% |
| k512_n2048_m512_u8 | 512 | 2048 | 8 | 512 | 21.21 | 24.51 | +13.5% |
| k512_n2048_m512_u16 | 512 | 2048 | 16 | 512 | 25.56 | 29.01 | +11.9% |
| k512_n2048_m512_u32 | 512 | 2048 | 32 | 512 | 36.54 | 40.00 | +8.7% |

### 6.2 非 128 对齐 N 与大 M 形状

| case | K | N | active | M | new | cann | gain | 说明 |
|---|---|---|---|---|---|---|---|---|
| fb_n192_m128_u16 | 2048 | 192 | 16 | 128 | 21.07 | 22.76 | +7.4% | N=192 满足 `N % 16 == 0`，走 key 1 |
| fb_bigM_m1024_u32 | 2048 | 1024 | 32 | 1024 | 85.58 | 87.81 | +2.5% | M=1024 > 640，走 key 0 基线 |

> N=192 在早期版本要求 N 按 128 对齐时曾回落基线（-7%），放宽到 16 对齐后由负转正。

---

## 7. 编译与部署

- `xllm_ops/build_aclnn.sh`：在 `ascend910b` 与 `ascend910_93` 的算子列表中均加入 `grouped_matmul_weight_nz_qwen`；
- `op_host/CMakeLists.txt`：
  - `add_ops_tiling_keys(OP_NAME GroupedMatmulWeightNzQwen TILING_KEYS 0 1)`；
  - `add_ops_compile_options(... OPTIONS --cce-auto-sync=on -Wno-deprecated-declarations -Wno-error)`；
  - `add_modules_sources(OPTYPE grouped_matmul_weight_nz_qwen ACLNNTYPE aclnn)`。

单独构建（开发调试用）：

```bash
cmake -DBUILD_OPEN_PROJECT=ON \
  -DASCEND_OP_NAME="grouped_matmul_qwen;moe_grouped_matmul;moe_grouped_matmul_swiglu;grouped_matmul_weight_nz_qwen" \
  -DASCEND_COMPUTE_UNIT=ascend910_93 \
  -DCUSTOM_ASCEND_CANN_PACKAGE_PATH=/usr/local/Ascend/cann-9.2.2 \
  -DENABLE_AICPU=OFF -DENABLE_BUILT_IN=OFF -DENABLE_OPS_HOST=ON -DENABLE_OPS_KERNEL=ON \
  <repo>/xllm_ops

cmake --build . --target grouped_matmul_weight_nz_qwen_ascend910_93 -j 16
cmake --build . --target op_host_aclnn -j 16
```

A2 构建时把 `-DASCEND_COMPUTE_UNIT` 与目标名中的 `ascend910_93` 换成 `ascend910b`。

注意事项：

- kernel 不是直接编仓库源码：会先拷到 `build*/binary/<cu>/src/<op>/op_kernel/`，
  由 `*_src_copy.done` 门控；改头文件后必须删该 done（以及 `binary/<cu>/gen/<op>_<n>.done`）才会重编；
- 构建后检查内核符号：`nm <op>.o | grep ' T '` 应有两个符号（key 0 / key 1）。

---

## 8. 测试

`test/python_test/test_grouped_matmul_weight_nz_qwen.py`（33 个正确性 case + 3 个参数校验负例），
CPU fp32 golden 对比，容差 `max abs err ≤ 5e-3`：

| 覆盖维度 | case 示例 | 路径 |
|---|---|---|
| 基本形状 | K2048_N1024、K512_N2048、N144、count_type | key 1 |
| 最小/极端形状 | min_K16_N16_M16（K=N=16）、single_token_M1（M=1）、m_tail_129（M 尾块） | key 1 |
| M 分发边界 | M640_boundary（M=640 → key 1）、fallback_M641_boundary（M=641 → key 0） | key 1 / key 0 |
| N 对齐与列宽选择 | N192_tail、N320_tail、N10240_limit（N 上限） | key 1 |
| 分块边界 | expert_m_gt_baseM（单专家 > baseM，blockDimM>1）、tile_tail_2d（M/N 二维尾块） | key 1 |
| group_list 形态 | zero_experts（首/中/尾零行专家）、count_type_zeros（count 语义 + 零行）、group_list_lt_E（G<E）、nonuniform_counts | key 1 |
| 非 2 的幂 K | K48（key 1）、fallback_K48（key 0） | key 1 / key 0 |
| 基线回落（形状边界） | fallback_bigM、fallback_M641_boundary、fallback_single_expert_M641、fallback_single_expert_bigM、fallback_large_M（M=2048） | key 0 |
| 基线回落（参数形态） | fallback_count_type（count 语义）、fallback_zero_experts、fallback_count_type_zeros、fallback_group_list_lt_E、fallback_nonuniform | key 0 |
| 基线回落（K/N 边界） | fallback_K16_min、fallback_K48、fallback_N16_min、fallback_N320_tail、fallback_N10240_limit | key 0 |
| 参数校验负例 | reject_N_over_limit（N>10240）、reject_group_list_longer_than_E（G>E）、reject_weight_k_mismatch | aclnn 拒绝 |

> `fallback_single_expert_bigM` 覆盖基线 `MNBlockIdxCompute` 的 `blockDimM > 5` 对角分块路径。

基准脚本 `bench_gmm_wnz_qwen.py` 覆盖 8 个正确性 case 与 31 个性能 case；
每个 case 用独立子进程运行（同进程累积多个 NPU graph 会触发 aicore exception）。

---

## 9. 已知限制与后续工作

| 限制 | 影响 | 后续 |
|---|---|---|
| 仅支持 bf16 + NZ 权重 + 无 bias / 无量化 / 无 per-token scale | 其他形态不支持 | 调用方继续走原始 `aclnnGroupedMatmulWeightNz` |
| weight 必须调用方预转 NZ | 未转换会触发参数校验失败 | 可在调用方封装中统一 `npu_format_cast` |
| `K % 16 == 0`、`K < 65536`、`N ≤ 10240` | 超界直接报错 | 按模型实际形状收紧即可 |
| 总 `M > 640` 回落基线 | 大 M 无法享受专用 kernel 收益 | 基线 kernel 已保证与 CANN 打平（+2.5%） |
| A3 已上板验证；A2 已接入构建配置并完成交叉编译，尚未上板验证 | A2 需补上板精度与性能验证 | A2 上板验证 |
| 未接图模式 | 目前通过 torch_npu 单算子调用 | 需补 GE 融合规则 |

---

## 10. 文件清单

| 文件 | 作用 |
|---|---|
| `op_host/grouped_matmul_weight_nz_qwen_def.cpp` | 算子原型：3 入 1 出、4 属性、AICore 配置 |
| `op_host/grouped_matmul_weight_nz_qwen_proto.cpp` | InferShape / InferDataType |
| `op_host/grouped_matmul_weight_nz_qwen_tiling.h/.cpp` | 参数校验、分发规则、tiling 推导 |
| `op_host/op_api/aclnn_grouped_matmul_weight_nz_qwen.h/.cpp` | aclnn 两段式接口与参数检查 |
| `op_host/op_api/grouped_matmul_weight_nz_qwen_l0.h/.cpp` | L0 执行器封装 |
| `op_kernel/grouped_matmul_weight_nz_qwen.cpp` | kernel 入口，按 tiling key 分派 |
| `op_kernel/grouped_matmul_weight_nz_qwen.h` | Qwen 专用 kernel 实现 |
| `op_kernel/grouped_matmul_weight_nz_qwen_utils.h` | 公共类型/常量 |
| `op_kernel/baseline/grouped_matmul_kernel.h` | 基线回落 kernel |
| `op_kernel/baseline/grouped_matmul_utils.h` | 基线工具 |
| `test/python_test/test_grouped_matmul_weight_nz_qwen.py` | pytest 用例 |
| `test/python_test/RegisterOps.cpp` / `custom_ops.py` | PyTorch 侧绑定与封装 |
| `xllm_ops/build_aclnn.sh` | 注册到 `ascend910b` / `ascend910_93` 算子列表 |
