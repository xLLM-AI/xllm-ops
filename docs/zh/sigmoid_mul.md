<!-- Copyright 2026 The xLLM Authors. All Rights Reserved.
SPDX-License-Identifier: Apache-2.0 -->

# SigmoidMul 算子接口说明

## 产品支持情况

| 产品 | 是否支持 |
| --- | :---: |
| Ascend 950PR/Ascend 950DT | √ |
| Atlas A3 训练系列产品/Atlas A3 推理系列产品 | √ |
| Atlas A2 训练系列产品/Atlas A2 推理系列产品 | × |

实现说明：

- Ascend 950（A5，`DAV_3510`，arch35）走 VF 向量实现
  （`op_kernel/arch35/sigmoid_mul_vf.h`），使用 `__simd_vf__` / `AscendC::MicroAPI`，
  编译选项开启 `--cce-auto-sync=off`，同步由 kernel 显式管理。
- Atlas A3（`ascend910_93`，arch22）沿用原有 `sigmoid_mul.h` 实现。
  OpDef 中保留了 `ascend910b` 配置，但 A2 尚未验证。

## 功能说明

`SigmoidMul` 在单个 kernel 内完成逐元素融合计算：

```text
y = x * sigmoid(gate) = x / (1 + exp(-gate))
```

其中 `gate` 支持与 `x` 同形状的逐元素模式，也支持 `[M, 1]` 的行广播模式。
对应原始小算子链路为 `Sigmoid(gate)` + `Mul(x, sig)`，融合后省去一次 kernel
下发以及 sigmoid 中间结果的一次 GM 写、一次 GM 读。

数值路径：

1. BF16 输入在向量寄存器内解包并提升到 FP32；
2. sigmoid 计算顺序为 `Muls(-1) → Exp → Adds(1) → Div(1, ·)`，随后与 `x` 相乘；
3. 结果按 `CAST_RINT` 舍入回 BF16 输出；
4. A5 的 FP32 中间量全程保留在向量寄存器中，不占用 UB scratch。

## 符号与形状

```text
M = x.dim(0)          行数
N = x.dim(1)          尾维，同时是广播模式的行宽
```

| 名称 | 方向 | 数据类型 | Shape | 说明 |
| --- | --- | --- | --- | --- |
| `x` | 输入 | BF16 | `[M, N]` | 数值张量，ND 格式 |
| `gate` | 输入 | BF16 | `[M, N]` 或 `[M, 1]` | 门控张量；`[M, 1]` 时按行广播 |
| `y` | 输出 | BF16 | `[M, N]` | 逐元素结果，shape 必须与 `x` 一致 |

各项约束与校验情况：

| 项 | 约束 | 违反时 |
| --- | --- | --- |
| rank | `x`、`gate`、`out` 均必须为 2 维 | `ACLNN_ERR_PARAM_INVALID` |
| dtype | `x/gate/out` 必须同为 BF16；`FP16/FP32` 不支持 | `ACLNN_ERR_PARAM_INVALID` |
| format | 必须为 ND，不允许私有格式 | `ACLNN_ERR_PARAM_INVALID` |
| 尾维 `N` | `128 ≤ N ≤ 16384` 且 `N % 16 == 0`（BF16 下 32B 对齐） | `ACLNN_ERR_PARAM_INVALID` |
| `gate` 布局 | 与 `x` 同形状，或 `[M, 1]` 行广播；不支持其他广播形式 | `ACLNN_ERR_PARAM_INVALID` |
| 输出形状 | `out` 必须与 `x` 同形状 | `ACLNN_ERR_PARAM_INVALID` |
| 空 tensor | `M = 0` 且上述契约合法时接受，返回成功、`workspaceSize = 0`，不下发 kernel | — |

说明：

- 非连续输入由 aclnn 层通过 `Contiguous` 处理；
- 空 tensor 先做完整契约校验再短路，因此 `N = 0`、`N` 越界等仍会报错；
- host tiling 侧会再次校验 rank、gate 布局、尾维与 `x` dtype，失败返回 `GRAPH_FAILED`。

## 接口

### aclnn 两段式接口

```cpp
aclnnStatus aclnnSigmoidMulGetWorkspaceSize(
    const aclTensor *x,
    const aclTensor *gate,
    const aclTensor *out,
    uint64_t *workspaceSize,
    aclOpExecutor **executor);

aclnnStatus aclnnSigmoidMul(
    void *workspace,
    uint64_t workspaceSize,
    aclOpExecutor *executor,
    aclrtStream stream);
```

workspace：

- tiling 中 `ws[0] = 0`，算子自身不使用 workspace；
- 空 tensor 路径返回 `workspaceSize = 0` 且不下发 kernel。

### PyTorch 侧封装

`test/python_test/RegisterOps.cpp` 通过 `EXEC_NPU_CMD(aclnnSigmoidMul, ...)`
注册 `sigmoid_mul`，`custom_ops.py` 提供调用入口：

```python
custom_ops.sigmoid_mul_npu(x, gate)
# -> out，形状/ dtype 同 x
```

封装内先用 `at::empty_like(x)` 分配输出，再调用
`aclnnSigmoidMulGetWorkspaceSize` + `aclnnSigmoidMul`；调用方需保证
`x`、`gate` 在同一个 NPU 设备上，并满足上述形状与 dtype 约束。

## 实现概要

### Host Tiling

- tiling key：`(D_T_X, MODE)`，其中 `MODE = 0` 为逐元素模式，`MODE = 1` 为
  `[M, 1]` 广播模式；
- 逐元素模式按元素总数切核：`blockDim = min(ceil(totalNum / 4096), coreNum)`，
  每核 `blockFactor` 按 128 元素对齐；
- 广播模式按行切核：每核负责连续若干行，`blockDim = min(M, coreNum)`；
- UB 预算：
  - A3 按 `18 B/elem`（bf16 x/gate/out + fp32 x/gate/z 三组临时）
    并考虑双缓冲计算 `ubFactor`；
  - A5 的 FP32 中间量在寄存器内，UB 只双缓冲 BF16 x/gate/out，
    按 `12 B/elem`（另预留 4096 B）计算容量；广播模式额外预留每核
    gate 切片（BF16 输入 + FP32 sigmoid）所需空间；
  - A5 广播模式下 `ubFactor` 直接取满 UB 容量，使 `ubFactor ≥ rowWidth`
    时可把多行合并进一个 tile 批量处理。

### Kernel

- 双缓冲 `TQue<VECIN, 2>` / `TQue<VECOUT, 2>`，三级预取流水：
  `CopyIn(i+1)`、`Compute(i)`、`CopyOut(i-1)` 重叠执行；
- 逐元素模式：`SigmoidMulFlatVf` 一次完成解包、sigmoid、乘法和打包；
- 广播模式：
  - 先把本核负责的 gate 切片整体做一次 sigmoid，结果以 FP32 常驻 UB
    （`sigGateBuf_`）；
  - `ubFactor ≥ rowWidth` 时走 `ProcessBroadcastBatched` / `SigmoidMulBrcRowsVf`，
    一个 tile 搬运多行，逐行用 `DIST_BRC_B32` 广播该行 sigmoid 值；
  - 否则按行内 chunk 走 `SigmoidMulBrcVf` 通用路径；
- A5 下向量运算要求 `PipeBarrier<PIPE_V>()` 分隔，相关位置已显式插入；
- 空 tensor 的 tiling 设置 `blockFactor = 1`、`ubFactor = 2048` 保证
  `InitBuffer` 参数有效，实际不派发 kernel。

## 性能

A5（Ascend 950DT）上对融合算子与原始 `Sigmoid` + `Mul` 两算子做 msprof
采集（`--task-time=on --aic-metrics=PipeUtilization`，取稳态 `Task Duration`
中位数，单位 µs，2026-12-24）：

| Shape / 模式 | Sigmoid | Mul | 融合 SigmoidMul | 加速比 |
| --- | ---: | ---: | ---: | ---: |
| `[1, 1536]` 逐元素 | 1.531 | 1.377 | 1.464 | 1.99× |
| `[1, 1536]` 广播 | 1.407 | 1.492 | 1.474 | 1.97× |
| `[4096, 2048]` 逐元素 | 12.482 | 13.422 | 13.192 | 1.96× |
| `[4096, 2048]` 广播 | 1.599 | 14.605 | 7.257 | 2.23× |

说明：msprof 首次调用包含冷启动开销（单次约 5.6 µs），上表为稳态值；
绝对耗时随机器负载略有波动，加速比以同一次对照为准。

## 编译与测试

```bash
# 容器内编译 custom_ops 测试扩展（A5）
cd test/python_test && python3 setup.py build_ext --inplace

# Python 用例：18 组精度 + 空 tensor + 11 组非法输入
python3 -m pytest -q test_sigmoid_mul.py
```

C++ 侧 `test/cpp_test/sigmoid_mul_bench.cpp` 覆盖 8 组精度/性能 shape、
尾维非法、rank/gate/out/dtype 非法以及空 tensor 接受路径。

## 文件清单

| 文件 | 作用 |
| --- | --- |
| `xllm_ops/sigmoid_mul/op_host/sigmoid_mul_def.cpp` | 算子原型：2 入 1 出、BF16、ND、AICore 配置（含 `ascend950`） |
| `xllm_ops/sigmoid_mul/op_host/sigmoid_mul_tiling.cpp` | 形状/dtype 校验、A3/A5 UB 预算、切核与 tiling 参数 |
| `xllm_ops/sigmoid_mul/op_host/op_api/aclnn_sigmoid_mul.cpp` | aclnn 两段式接口、参数校验、空 tensor 短路 |
| `xllm_ops/sigmoid_mul/op_host/op_api/sigmoid_mul.cpp` | L0 API 分发与平台/dtype/形状校验 |
| `xllm_ops/sigmoid_mul/op_kernel/sigmoid_mul.cpp` | kernel 入口；A5 下声明 `KERNEL_TYPE_AIV_ONLY` |
| `xllm_ops/sigmoid_mul/op_kernel/sigmoid_mul.h` | arch22（A3）原有实现，按 arch 选择头文件 |
| `xllm_ops/sigmoid_mul/op_kernel/arch35/sigmoid_mul_vf.h` | A5 VF kernel：逐元素/广播、双缓冲流水、批量广播 |
| `xllm_ops/sigmoid_mul/op_host/CMakeLists.txt` | 按 SoC 设置编译选项（A5 使用 `--cce-auto-sync=off`） |
| `test/cpp_test/sigmoid_mul_bench.cpp` | C++ 精度、性能、契约与边界用例 |
| `test/python_test/test_sigmoid_mul.py` | Python 入口 pytest 用例 |
| `test/python_test/RegisterOps.cpp` / `custom_ops.py` | PyTorch 侧绑定与封装 |
