<!-- Copyright 2026 The xLLM Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License. -->

# 稠密 Block Table 地址翻译设计文档

## 1. 接口与用途

在分页 KV Cache 的 Attention 计算前，算子把请求的逻辑页号翻译为各层的物理页号。
算子只处理地址元数据，不搬移 K/V 数据。测试直接构造页表，无需加载模型权重。

[solution.py](solution.py) 提供三个调用入口。

- `prepare([X, M], {})` 校验一次输入，选择执行路径并保留输入张量引用。
- `prepared.run()` 读取当前的 X 和 M，在同一设备返回独立、连续的 INT32 输出。
- `run([X, M], {})` 依次完成准备和执行，适合单次调用。

| 输入或输出 | 形状 | 含义 |
| --- | --- | --- |
| X | `[R, C]` | R 个请求，每个请求有 C 个逻辑页号。任意负值表示无效位置 |
| M | `[B]` 或 `[L, B]` | 每层有 B 个非负物理页号。二维映射中 L 为层数 |
| Y | `[R, C]` 或 `[L, R, C]` | 形状由 M 的维数决定。M 为 `[1, B]` 时保留层维 |

例如，`X = [[0, 2, -7]]`、`M = [3, 0, 6, 1]` 时，输出为 `[[3, 6, -1]]`。

## 2. 算法与地址推导

令 `N = R × C`、`i = r × C + c`、`x = X[r, c]`。一维映射按 L = 1 计算。
对第 l 层，X、M、Y 相对各自起始指针的元素偏移分别为 `i`、`l × B + x` 和
`l × N + i`。INT32 的字节偏移为元素偏移乘 4。
张量起始指针已包含合法的 `storage_offset`，不再重复叠加。

- 当 `x < 0` 时，Y 对应位置统一写入 −1，包括 X 为 INT32_MIN 的情况。
- 当 `0 ≤ x < B` 时，Y 对应位置写入第 l 层的第 x 个物理页号。

按输出元素数 `L × N` 选择路径，映射宽度 B 不决定分支。

| 输出元素数 | 执行方式 | 设计依据 |
| --- | --- | --- |
| 0 | 直接返回空张量 | 避免启动空网格 |
| 1 至 32,767 | Triton 融合查表、负值判断和写回 | 减少小输入的算子提交和中间分配 |
| 32,768 及以上 | C++ 扩展调度原生 NPU Gather 和掩码写回 | 大输入使用原生批量索引，减少 Python 逐次调度 |

Triton 网格的两个维度分别对应位置块和层。每块最多 4,096 个位置，
尾块按 `i < N` 屏蔽越界访问。查表前先将负索引截到 0 并屏蔽读取。
仅 TILE 是编译期常量，N 和 B 作为运行时标量传入，并通过
`do_not_specialize` 排除按两者取值特化。不同 TILE 或指针对齐仍可能影响编译缓存。

[bindings/native_dense.cpp](bindings/native_dense.cpp) 将 X 展平，对负值取 0，
再将安全索引转换为 INT64。沿形状为 `[L, B]` 的映射表的第 1 维调用
`index_select`，得到 `[L, N]`。随后用原始 X 生成负值掩码，
在新结果上调用 `masked_fill_`，最后恢复输出形状。扩展负责主机调度，
生产环境中的张量运算均由 NPU 执行。

## 3. 输入校验、流与生命周期

`prepare` 在 [solution.py](solution.py) 中检查输入数量、空属性、INT32 类型、
同一 NPU、连续性和 `torch_npu.Format.ND` 存储格式。R 和 C 可以为零，L 和 B
至少为 1。各输入和输出的元素数均不得超过 INT32_MAX。准备阶段一次性回读
输入，检查 M 非负且 X 中非负页号小于 B。非法输入抛出 TypeError 或 ValueError。

准备对象持有输入张量引用和形状元数据，不保留输入值的主机副本。调用方可以
原地更新值或重新绑定存储，但须保持形状、类型、设备、连续 ND 布局及合法值域。
形状改变后须重新准备。每次执行均使用当前张量，之前返回的输出保持独立。

设备守卫将操作放在输入所在 NPU 的当前流上。调用方负责跨流生产与消费的依赖，
并将旧存储保留至相关操作完成。测试用 `wait_stream` 建立依赖，再核对更新前后
及重新绑定后的输出。

## 4. 基线及计时

正确性测试以独立 CPU 整数查表为标杆，逐元素比较输出，并检查维度、类型、
连续性、输入不变和存储独立性。任务书的性能基线先将 X 展平并转换为 INT64，
再截断负索引、逐层执行 `index_select`，最后用 `where` 恢复无效位置。

完整验收时，两侧各预热 50 次，交替测 6 轮，每轮 200 次。计时覆盖
`prepared.run()` 的 Python 提交、新输出、临时分配、设备执行和每轮末尾同步。
准备阶段和首次编译单独记录。小、大主用例的均值上限分别为 75 μs 和 60 μs。
均值节省、中位数节省和配对均值节省的 95% 置信区间下界均须大于零。
区间使用种子 20261031、10,000 次配对重采样和线性分位数。

[tests/benchmark.py](tests/benchmark.py) 用于测量当前实现的准备、首次运行、
预热后延迟及活跃分配峰值。它不执行双侧配对验收。对分流边界，测试覆盖
`[32, 255]` 和 `[32, 256]` 的 X 配合 `[4, 1021]` 的 M，
分别产生 32,640 和 32,768 个输出元素。

## 5. 内存与工程

每次调用的输出占 `4 × L × N` 字节。小输入直接写回输出。大输入额外使用
长度为 N 的安全索引、INT64 索引和负值掩码。掩码沿层维广播，结果原地填充，
避免再生成一份完整输出。调用之间不缓存输出或中间张量。

预热同步后记录 PyTorch NPU 活跃分配，重置峰值统计，执行一次完整调用并同步。
峰值增量计入新输出和临时张量，排除准备阶段已持有的输入。该值不等同于整卡
物理显存占用。完整验收还须跨流保留多份输出，释放重复调用的结果并同步后
检查活跃分配是否恢复。

## 6. 构建与复现

目标环境为 Ascend 910C、CANN 9.1.0 和配套的 PyTorch、torch_npu、Triton Ascend。
构建机用 CMake、Ninja 和兼容的 C++ 编译器预先生成 Python 扩展。安装时将
`_native_dense` 与 `solution.py` 放在同一个包中。部署环境须匹配构建时的
处理器架构、Python ABI、PyTorch 版本和 C++ ABI。

大输入首次准备时直接导入已安装的扩展。缺失或不兼容时报告导入错误，
不在运行时构建 C++ 扩展，也不切换执行路径。小输入仍使用 Triton 的内核编译缓存。
构建、安装和测试命令见 [README.md](README.md)。
