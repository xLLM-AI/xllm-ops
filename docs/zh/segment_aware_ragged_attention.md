# SegmentAwareRaggedAttention 算子设计文档

# 一、需求背景（required）

## 1.1 需求来源

面向 Ascend 950 的段感知 ragged prefill 注意力社区任务。采用 Ascend C 实现，通过 ACLNN 接口调用，代码位于 xllm-ops 的 `xllm_ops/segment_aware_ragged_attention/`。

## 1.2 背景介绍

### 1.2.1 SegmentAwareRaggedAttention 算子实现优化

精排 GR 请求由前缀段、交互段、候选段和后缀段构成。稠密 attention 将段规则展开为 token 级掩码，产生额外的掩码存储和无效矩阵计算。本算子直接使用段边界和规则规划计算，支持 MHA/GQA、ragged batch 与分页历史 KV。

### 1.2.2 标杆实现现状分析

#### 1.2.2.1 数据类型和数据格式

| 参数 | 方向 | 类型 | 格式 | 形状 |
| --- | --- | --- | --- | --- |
| query | 输入 | BF16 | ND | [total_q,8,D] |
| key、value | 输入 | BF16 | ND | [total_q,Hkv,D] |
| q_seq_starts | 输入 | INT32 | ND | [B+1] |
| segment_offsets | 输入 | INT32 | ND | [B,S+1] |
| segment_rules | 输入 | INT32 | ND | [S] |
| prefix_lens | 输入 | INT32 | ND | [B] |
| key_cache、value_cache | 输入 | BF16 | ND | [N,128,Hkv,D] |
| block_table | 输入 | INT32 | ND | [B,P] |
| sm_scale | 输入 | FP32 | ND | 标量或 [1] |
| output | 输出 | BF16 | ND | [total_q,8,D] |

D 为 head 维度，支持 32、64、128。Hkv 为 KV head 数，支持 1、2、4、8，GQA 分组数为 `kv_group=8/Hkv`。B 为请求数，S 为各请求的段数，N 为 cache 物理块数，P 为页表宽度。

输入与输出均采用连续 ND 布局，具体约定如下。

- `q_seq_starts` 为 live token 在打包张量中的累加偏移，首项为 0，末项为 total_q。
- `segment_offsets[b]` 为请求 b 的逻辑段边界，首项为 0，非递减，末项为逻辑序列长度 L_b。不同请求可以使用不同段长，各请求共用长度为 S 的规则序列。
- `prefix_lens[b]` 为已命中的历史前缀长度，取 0 或 128 的整数倍，且不超过 L_b。请求的 live 长度为 `L_b-prefix_lens[b]`，须等于相邻 q_seq_starts 之差。
- 逻辑 KV 由历史前缀与本请求 live K/V 顺序拼接。前缀的逻辑块号通过 `block_table[b]` 映射到 key_cache、value_cache 的物理块，每块包含 128 个 token。被引用页号须位于 `[0,N)`，未引用槽位可为 -1。
- 无历史前缀命中时，cache 和页表提供非空占位张量，计算使用 live K/V。占位 cache 和未引用页表槽位的内容不参与计算。
- `sm_scale` 为一个有限 FP32 实数，支持 rank-0 标量或形状 [1]，可取正数、零或负数。
- query、key、key_cache 的浮点输入取有限值，value、value_cache 的输入范围为 [-2,2]。key 与 value、key_cache 与 value_cache 分别具有相同形状和类型。
- output 与 query 具有相同形状和 BF16 类型，独立分配存储空间。

```text
total_q = sum_b(L_b - prefix_lens[b])
q_seq_starts[b+1] - q_seq_starts[b] = L_b - prefix_lens[b]
```

#### 1.2.2.2 标杆算子实现描述

精度标杆在 CPU 使用 PyTorch float64 计算。按请求重建分页前缀与 live K/V，展开 GQA 映射，计算 QK、规则掩码、softmax 和 PV。结果以 float64 保留用于严格精度判定，并收窄为 BF16 保存 golden 文件。

性能标杆为 torch_npu.npu_fusion_attention，使用完整 token 级段掩码、sparse_mode=0 和全序列窗口。基准及被测算子使用同一组输入和设备，按 Device task 平均耗时比较。

#### 1.2.2.3 标杆算子实现流程

对于逻辑 query 位置 i、所在段 s，规则 0 的可见集合为 [0,i]，规则 1 为 [0,off[s+1])，规则 2 为 [0,off[s]) 与 {i} 的并集。rule 2 可以看到前面各段，在同一段内仅能看到自身。不同请求分别计算。

##### 数学公式

令 hkv=floor(h/(8/Hkv))，K_b、V_b 为请求 b 的完整逻辑 KV，J_b(i) 为可见集合。逻辑位置 i 对应的打包 query 位置为 `p=q_seq_starts[b]+i-prefix_lens[b]`，query 仅包含 live token。softmax 的归一化范围为 J_b(i)。

```text
score_j = dot(query[p,h,:], K_b[j,hkv,:]) * sm_scale
m = max(score_j for j in J_b(i))
weight_j = exp(score_j - m) / sum(exp(score_t - m) for t in J_b(i))
output[p,h,:] = cast_bfloat16(sum(weight_j * V_b[j,hkv,:] for j in J_b(i)))
```

# 二、需求分析（required）

## 2.1 外部组件依赖

| 组件 | 用途 |
| --- | --- |
| CANN 配套工具链 | Ascend C 编译、算子注册、ACLNN 运行时 |
| xllm-ops | 仓内构建、打包、Host 与 Kernel 工程集成 |
| CATLASS | Cube 与 Vector 协同计算辅助设施，由仓库 third_party 提供 |
| TileLang 辅助头文件 | 设备侧辅助实现，以本地头文件形式集成并保留许可与来源 |
| PyTorch、torch_npu、NumPy、ml_dtypes | 数据生成、参考计算和测试 |

验证环境为 Ascend950PR、CANN 9.1.0、PyTorch 2.10.0+cpu、torch_npu 2.10.0.post4、NumPy 1.26.4。设备执行通过 ACLNN 完成。

## 2.2 内部适配模块

OpDef、InferShape/InferDataType、Host Tiling、段元数据与任务调度、Ascend 950 设备实现、ACLNN 调用示例和精度测试分别放置于仓内对应目录。

## 2.3 需求模块设计

### 2.3.1 算子原型

```text
SegmentAwareRaggedAttention(query, key, value, q_seq_starts,
    segment_offsets, segment_rules, prefix_lens,
    key_cache, value_cache, block_table, sm_scale) -> output
```

### 2.3.2 算子相关约束

支持连续 ND、8 个 query heads、D=32/64/128、kv_group=1/2/4/8。分页块大小为 128，命中前缀按块对齐。仅覆盖 prefill。设备根据段规则计算可见性，完整 token 级掩码由测试标杆使用。

# 三、需求详细设计（required）

## 3.1 调用方式

构建时由 `op_host` 生成接口头文件 `aclnnop/aclnn_segment_aware_ragged_attention.h`。调用 `aclnnSegmentAwareRaggedAttentionGetWorkspaceSize` 获得 workspace 字节数及 executor，按返回值分配 workspace，再调用 `aclnnSegmentAwareRaggedAttention` 在传入 stream 上异步执行。同步后读取输出并释放 ACL 资源。 [ACLNN 调用示例](../../xllm_ops/segment_aware_ragged_attention/examples/test_aclnn_segment_aware_ragged_attention.cpp)

```cpp
aclnnStatus aclnnSegmentAwareRaggedAttentionGetWorkspaceSize(
    const aclTensor* query, const aclTensor* key, const aclTensor* value,
    const aclTensor* qSeqStarts, const aclTensor* segmentOffsets,
    const aclTensor* segmentRules, const aclTensor* prefixLens,
    const aclTensor* keyCache, const aclTensor* valueCache,
    const aclTensor* blockTable, const aclTensor* smScale,
    const aclTensor* output, uint64_t* workspaceSize,
    aclOpExecutor** executor);

aclnnStatus aclnnSegmentAwareRaggedAttention(
    void* workspace, uint64_t workspaceSize,
    aclOpExecutor* executor, aclrtStream stream);
```

## 3.2 需求总体设计

采用 mixed AIC/AIV 流水。AIC 执行矩阵乘，AIV 根据段规则处理 score、在线 softmax 和输出更新。query/key 块大小为 128，按段关系跳过无效块，对 rule 2 的同段部分处理自身 token。分页命中前缀通过 block_table 读取，live 部分直接读取连续 K/V。

### 3.2.1 Host 侧设计

#### 3.2.1.1 分核策略

Host 读取平台 AIC 核数并生成 usedCoreNum。950 默认使用 32 个流水 stage，跨阶段通知间隔为 4。Tiling 下发 batch、totalQ、Hkv、D、段数、页表宽度、GQA 分组和流水参数。段调度在设备侧结合请求边界执行。

#### 3.2.1.2 数据分块和内存优化策略

流水中间数据按核和 stage 分配。每个 stage 包含两个 BF16 的 128×128 缓冲、一个 128×D BF16 输出缓冲及一个 FP32 的 128×128 score 缓冲。

```text
perCoreBytes = 32 * (128*128*2*2 + 128*D*2 + 128*128*4)
scoreGuardBytes = align_up(2*usedCoreNum, 512)
workspaceBytes = 16*1024*1024 + scoreGuardBytes + usedCoreNum*perCoreBytes
```

workspace 的实际申请值以接口返回值为准。完整 attention score 和 token 级掩码均不作为持久化设备中间矩阵保存。

片上 LocalMemory 随设备执行路径规划。常规流式路径在 AIC 的 L1 暂存 Q、K、V 和概率分块，在 L0 完成矩阵乘。AIV 的 UB 保存当前分块的 score、行最大值、归一化和及段元数据。片上缓冲按 tile 循环复用。上式描述的是 GM workspace。

#### 3.2.1.3 tilingKey 规划策略

950 通过 tilingKey 2、3、4、5 编译并调度通用、分页前缀、复杂流式和配对计算路径。Host 按 D、batch、段数、页表宽度与 query 长度选择 key。优先选择适用的分页前缀路径，其次选择复杂流式或配对路径，其余使用通用路径。Kernel 继续检查前缀长度和 sm_scale，对分页命中、非默认 scale 等条件选择相应实现。

当 `sm_scale` 为零时，按段规则直接计算可见 V 的均值，跳过 QK 点积。计算按请求递增累加可见前缀，rule 2 另计当前 token 的 V。对运行大幅值输入的零缩放场景，pytest 提供覆盖四个 tiling key 的回归用例。

当 `abs(sm_scale) >= 2^64` 或 `sm_scale` 为非零次正规数时，950 直接使用宽点积。其余非零缩放场景中，AIV 分片检查 Q、实时 K 和页表引用的缓存 K 的幅值，AIC 可同时准备常规计算。常规输出写完后，仅 AIV 同步并读取风险标志。发现分数可能溢出时，AIV 用宽点积重算并覆盖输出。BF16 QK 点积以宽定点数累加，按缩放值的符号比较，在定点域中减去行内极值后乘以 `abs(sm_scale)`，再计算指数。每行只遍历段规则允许的 key，并按相同的分页和 GQA 规则读 KV。

#### 3.2.1.4 数据检测

Host/API 检查 rank、dtype、shape 关系、head 配比与支持维度。段边界、前缀长度、页号和值域遵循调用方数据契约。输出独立分配，形状与 query 一致。

全空 Q/K/V 在 ACLNN 层走零 workspace 返回。空 cache 或空页表由 tiling 拒绝。两类空输入均不启动算子 Kernel。

### 3.2.2 Kernel 侧设计

#### 3.2.2.1 Kernel 侧实现描述

设备入口按 mixed AIC 1∶AIV 2 执行。任务按请求、head 与 query tile 分配，并根据规则生成有效 KV 计算范围。QK 在 Cube 上完成，Vector 以 FP32 score 处理掩码和 softmax。在线维护最大值、归一化和输出累加状态，完成 PV 后写出 BF16 输出。跨核事件协调 score、概率和输出缓冲的生产与消费。

#### 3.2.2.2 Ascend C 实现流程

1. 读取 Tiling 与段元数据，为当前 query tile 确定有效 KV 块。
2. 从分页 cache 或连续 live 张量读取 K/V，由 AIC 计算 QK。
3. AIV 按段规则处理可见性，更新在线 softmax 的行最大值、归一化和与当前概率分块。
4. AIC 完成 PV，AIV 合并当前分块与历史累加结果，归一化后写回 BF16。

实现包含针对不同形状的配对计算、前缀流水及寄存器向量处理。

#### 3.2.2.3 与标杆实现的差异及原因

| 项目 | 算子实现 | 作用 |
| --- | --- | --- |
| 可见性 | 使用段元数据规划有效块 | 跳过无效计算 |
| softmax | 分块在线更新 | 控制中间内存 |
| 历史前缀 | 分页读取 | 支持 KV cache 命中 |
| GQA | 按 head 分组读取 KV | 避免完整物化展开 |
| 计算精度 | 设备矩阵计算与 FP32 向量处理 | 在精度门槛内提高吞吐 |

## 3.3 支持硬件

本文描述的实现面向 Ascend 950，设备入口位于 `op_kernel/segment_aware_ragged_attention.cpp`，通过 `build_aclnn.sh` 中的 A5 分支纳入构建，验证硬件为 Ascend950PR。

## 3.4 算子约束限制

段序列采用 `[rule0 前缀段, rule1 交互段, rule2 候选段 × n, rule2 后缀段]`。支持最多 1024 个候选段、候选段长 2～512，以及不同长度的 batch 组合。段内与段间可见性按 §1.2.2.3 定义。

输入满足 §1.2.2.1 的形状、类型、边界和分页关系。实现面向 prefill，不支持 decode、MLA、一般广播和非连续张量。空输入不在支持范围内，无 cache 命中使用非空占位 cache 和页表。相同输入重复执行须满足 §5.1 的精度要求。

# 四、特性交叉分析

| 特性交叉项 | 处理方式 |
| --- | --- |
| D 与 GQA | 32/64/128 与 1/2/4/8 分组组合验证 |
| 分页与 ragged batch | 按请求独立重建逻辑 KV，统一映射 live query |
| 规则与块边界 | 段边界决定有效区间，块内执行规则处理 |
| 非默认 scale | 设备分派覆盖正、零、负及不同形状 |
| 短尾与不同段长 | 尾部按有效行列处理 |

# 五、可维可测分析

## 5.1 精度标准与性能标准

### 精度标准

正式精度验证包含 66 条用例，由 16 条固定用例、38 条采样用例和 12 条代表性组合构成，覆盖 head 维度、GQA 分组、分页 cache 和异构 batch。Q/K 使用标准正态分布采样并转换为 BF16，完整逻辑 V 使用标准正态分布采样、裁剪至 [-2,2] 后转换为 BF16。按逻辑序列截取 live K/V，并将命中前缀按随机物理页映射写入 cache。默认 sm_scale 采用 FP32 的 `1/sqrt(D)`。

算子目录下的 `tests/pytest/` 将 66 条精度用例及溢出回归直接写在 pytest 参数里。测试通过仓内 `custom_ops` 绑定调用 ACLNN，与 CPU float64 参考结果比对，并可导出逐例精度报告。仓内 ACLNN 示例覆盖 tiling key 2、3、4、5 和单段边界。 [用例清单](../../xllm_ops/segment_aware_ragged_attention/tests/pytest/test_segment_aware_ragged_attention.py) · [构建与验证](#构建与验证)

逐例将实际输入转换为 float64，计算未收窄参考结果。整体最大绝对误差须小于 1e-2，rule 2 行最大绝对误差须小于 5e-3。Top-10 一致率作为报告指标。

BF16 输出同时采用混合容差判定，逐元素匹配条件为 `abs(actual-reference) <= 2^-7 + 2^-7*abs(reference)`，匹配比例至少为 0.99，最大绝对误差上限为 0.1 与 32×ULP 的较大值。ULP 表示对应幅值下 BF16 相邻可表示数的间距。混合容差与上述整体、rule 2 误差条件同时满足。

### 性能标准

性能验证包含 16 条用例，覆盖基础请求、多 batch、候选段数与段长变化、分页命中、GQA 和 head 维度变化。基准采用 §1.2.2.2 定义的稠密段掩码注意力实现，基准与被测算子使用相同设备、输入和采样次数。基准以 BSND 布局按各请求的实际长度执行，每轮将各请求的 attention Device task 耗时求和。以轮为单位预热 20 次、测量 100 次，通过 msprof Device task 平均耗时计算 `加速比=基准平均耗时/算子平均耗时`，逐例要求不低于 1.8 倍。输入准备、KV 拼接、基准掩码构造和 Host 开销不计入 attention kernel 计时。

### 补充验证

内存验证逐例记录实际输入、输出和接口返回的 workspace 字节数，按返回值申请并在执行完成后释放，无独立容量上限。扩展精度验证覆盖零 Q/K、常量 V、正/零/负 scale、rank-0 和 [1] 两种 scale 形状，并通过 ACLNN 接口检查验证边界处理。

## 5.2 兼容性分析

算子使用 xllm-ops 的 `xllm_ops/build.sh` 构建 OPP，并通过 ACLNN 两阶段接口调用。Host 定义负责算子注册、形状与类型推导及 Tiling，设备实现负责计算。PyTorch 等测试工具用于输入生成和参考计算，设备执行使用 CANN 运行时。第三方辅助代码以本地头文件形式集成，保留对应许可和来源信息。

### 构建与验证

在仓库根目录执行以下命令。安装和测试使用独立的 OPP 目录，`ASCEND_RT_VISIBLE_DEVICES` 选用实际的 Ascend 950 卡号。

```bash
export CANN_PATH=/path/to/cann
source "$CANN_PATH/set_env.sh"
git submodule update --init -- third_party/catlass
bash xllm_ops/build.sh --pkg --soc=ascend950 \
    --ops=segment_aware_ragged_attention --vendor_name=sara950 -j8

SARA_INSTALL_ROOT=$(mktemp -d)
bash "xllm_ops/build_out/cann-ops-xllm-sara950_linux-$(uname -m).run" \
    --quiet --install-path="$SARA_INSTALL_ROOT"
export ASCEND_CUSTOM_OPP_PATH="$SARA_INSTALL_ROOT/vendors/sara950_xllm_math"
export LD_LIBRARY_PATH="$ASCEND_CUSTOM_OPP_PATH/op_api/lib:${LD_LIBRARY_PATH:-}"
export ASCEND_RT_VISIBLE_DEVICES=0
```

编译并运行 ACLNN 示例。

```bash
op_dir=xllm_ops/segment_aware_ragged_attention
example="$SARA_INSTALL_ROOT/test_aclnn_segment_aware_ragged_attention"
g++ -O2 -std=c++17 "$op_dir/examples/test_aclnn_segment_aware_ragged_attention.cpp" \
    -I"$CANN_PATH/include" -I"$ASCEND_CUSTOM_OPP_PATH/op_api/include" \
    -L"$CANN_PATH/lib64" -L"$ASCEND_CUSTOM_OPP_PATH/op_api/lib" \
    -lcust_opapi -lascendcl -lnnopbase -o "$example"
"$example"
```

安装 pytest、PyTorch 和配套的 `torch_npu` 后，构建仓内共用的 Python 扩展并运行完整精度测试。需要单例复测时可追加 `-k base_b1`。

```bash
(cd test/python_test && python setup.py build_ext --inplace)
PYTHONPATH="$PWD/test/python_test:${PYTHONPATH:-}" \
    python -m pytest -q xllm_ops/segment_aware_ragged_attention/tests/pytest \
    -o junit_family=xunit1 --junitxml=/tmp/segment_accuracy.xml
```
