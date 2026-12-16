# FusedGatedInjectGroupRmsNorm

Ascend Atlas 800T A3（`ascend910_93`）上的单核融合算子：把子层输出按逐流门控注入 `num_streams` 路残差，并对每一路残差在通道维上做 RMSNorm，一次调用同时产出 `normed` 与 `residual_out`。

```text
combined     = residual + gate_s * output
mean_sq      = mean(combined^2, dim = group_size)
normed       = combined * rsqrt(mean_sq + epsilon) * (weight + (add_gamma_offset ? 1 : 0))
residual_out = combined
```

- 记 `R = prod(leading_shape)`、`S = num_streams`、`G = group_size`、`W = S * G`；
- `residual` 形状 `[..., W]`，`output` 形状 `[..., G]`（沿 `S` 路复用），`gate` 形状 `[..., S]`，`weight` 形状 `[W]`；
- 归约维是**每条流各自**的 `G` 个通道，`S` 路之间互不影响；
- 内部全程 FP32，输出按原 dtype 只舍入一次；`normed` 与 `residual_out` 是两个独立输出张量，不与输入复用。

## 支持范围

| 项 | 范围 |
|---|---|
| dtype | BFLOAT16 / FLOAT16 / FLOAT32（四个输入、两个输出一致） |
| shape | `rank ∈ [2, 8]`，支持动态 shape 与动态 rank；任意 `num_tokens`、`num_streams`、`group_size` |
| `group_size` | 任意正整数，覆盖非 32B 对齐尾部（如 `195`）、非 2 的幂（`2560/3072/3584/5120`）、超宽（`8192`） |
| 属性 | `epsilon > 0`（默认 `1e-6`）、`add_gamma_offset ∈ {false, true}`（默认 `true`） |
| 空张量 | `num_tokens == 0` 直接成功返回，不启动 kernel |
| 排布 | 连续 ND；非连续输入由 `AutoContiguous` 适配（性能路径要求连续） |
| 输出 dtype | 与 `residual` 一致，独立分配 |
| workspace | 算子 workspace 为 `0`（tiling `workspaceSizes[0]=0`）；ACLNN 返回值固定含 512 B 框架 tiling/op-para 缓冲（`opParaSize=96 B` 按 512 B 对齐），非中间缓冲 |

运行期零额外 HBM workspace 的结构性前提是「归约粒度与分核粒度对齐」：每个核持有完整的归一化行（整条 token，或单个 `(token, stream)`），均值只在核内产生，因此不需要 workspace 承载部分和。

## 目录结构

```text
xllm_ops/fused_gated_inject_group_rms_norm/
├── CMakeLists.txt                                   # 子目录聚合，纳入统一构建
├── README.md
├── op_host/
│   ├── CMakeLists.txt                               # --cce-auto-sync=on 等编译选项
│   ├── fused_gated_inject_group_rms_norm_def.cpp        # 算子原型：4 入 2 出、3 dtype、2 属性
│   ├── fused_gated_inject_group_rms_norm_infershape.cpp # 输出形状 / dtype 推导
│   ├── fused_gated_inject_group_rms_norm_tiling.cpp     # 校验、UB 预算、模式选择、分核
│   ├── fused_gated_inject_group_rms_norm_tiling.h       # 13 字段 TilingData
│   └── op_api/
│       ├── aclnn_fused_gated_inject_group_rms_norm.h    # 两段式 ACLNN 接口
│       ├── aclnn_fused_gated_inject_group_rms_norm.cpp  # 参数校验、空张量短路、零 workspace
│       ├── fused_gated_inject_group_rms_norm.h          # l0op 声明
│       └── fused_gated_inject_group_rms_norm.cpp        # l0op 实现，零拷贝直写输出
└── op_kernel/
    ├── fused_gated_inject_group_rms_norm.cpp            # 入口（AIV only），按 TilingKey 分发
    ├── fused_gated_inject_group_rms_norm.h              # TilingView、DataCopyPad、两阶段归约
    ├── fused_gated_inject_group_rms_norm_row.h          # ROW_FULL 主路径
    └── fused_gated_inject_group_rms_norm_split_d.h      # SPLIT_D 兜底
```

两种 kernel 模式：

- **ROW_FULL（主路径）**：按 token 分核，每核拥有整条 token 的全部 `S` 路残差，整行驻留 UB、**单遍**完成。残差按 `stream_chunk` 分批搬运，队列跨 token 连续预取；双缓冲时下一个 token 的 gate/output 行在本次计算期间预取，非常驻 weight 的 gamma 走独立暂存队列（`row_prefetch` tiling 字段控制）。`output` 行每 token 只读一次、在 `S` 路间复用；`weight` 在预算允许时整条常驻并跨 token 复用；平方和用「64 lane 累加 + 一次 `WholeReduceSum`」两阶段归约；同一 stream 内先写 `residual_out` 再算 `normed`。
- **SPLIT_D（兜底）**：按 `(token, stream)` 分核，`chunk_size`（默认 `min(G, 2048)`，向下 64 对齐）分段两遍——第一遍合成 `combined`、累加平方和并写 `residual_out`，第二遍从原始输入重新合成 `combined` 后乘 `weight` 与 `rsqrt` 写 `normed`。用于整行预算放不下的配置（`G = 8192` 在各 dtype 下均走此模式）。

`TilingKey = dtypeKey * 10 + mode`，`dtypeKey`（FP16=1 / FP32=2 / BF16=3）× `mode`（ROW_FULL=0 / SPLIT_D=1），即 `10/11`（FP16）、`20/21`（FP32）、`30/31`（BF16）。

`weight` 常驻条件：ROW_FULL 且 `tokens_per_core >= 2` 且计入常驻 weight 与预取额外槽位后的 UB 预算不超过 `UB - 8192`；kernel 在 `G * sizeof(T) % 32 != 0` 时会自动关闭常驻（改逐 stream 从 GM/L2 读取），结果仍然正确。

## 构建

在仓库 `xllm_ops` 目录下使用统一构建入口，只出本算子的单算子包：

```bash
bash build.sh --pkg --ops=fused_gated_inject_group_rms_norm --soc=ascend910_93
```

安装并使能（CANN 9.1.0 默认安装路径，按实际环境调整）：

```bash
./build_out/cann-ops-xllm-custom_linux-aarch64.run --quiet --nox11 --force
source /usr/local/Ascend/cann-9.1.0/opp/vendors/custom_xllm_math/bin/set_env.bash
```

注意事项：

- 单算子包用于隔离验证；正式安装使用含所需其他算子的完整包，只装单算子包会让 vendor 中其余自定义算子缺失；
- 本算子属于 `aclnn_exclude` 组。单算子过滤构建时，构建系统可能缺 autogen 默认组的 ini，导致包不完整；官方全量构建与 CMake 包不受影响。本地单算子调试可同时带一个默认组算子规避，例如 `--ops=fused_gated_inject_group_rms_norm,beam_search_group`；
- `build/binary` 是增量产物，kernel 源码改动后需先移除或改名再构建，否则 `.o` 不会重编。

## ACLNN 调用示例

两段式：先取 workspace 大小（算子为 0；ACLNN 返回值含 512 B 框架 tiling 缓冲）与执行器，再在指定 stream 上执行。

```cpp
#include "aclnn_fused_gated_inject_group_rms_norm.h"

// residual: [R, W], output: [R, G], gate: [R, S], weight: [W]
// normed / residual_out: [R, W]，与 residual 同 dtype，独立分配
uint64_t workspaceSize = 0;
aclOpExecutor* executor = nullptr;

aclnnStatus ret = aclnnFusedGatedInjectGroupRmsNormGetWorkspaceSize(
    residual, output, gate, weight,
    /*epsilon=*/1e-6,
    /*addGammaOffset=*/true,
    normedOut, residualOutOut,
    &workspaceSize, &executor);
if (ret != ACLNN_SUCCESS) { /* 161001 空指针 / 161002 参数非法 */ }

// workspaceSize = 512 B（框架 tiling/op-para 缓冲），必须按返回值分配
void* workspace = nullptr;
if (workspaceSize > 0) {
    aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
}
ret = aclnnFusedGatedInjectGroupRmsNorm(workspace, workspaceSize, executor, stream);
// 执行完成后 aclrtFree(workspace)
// 随 stream 异步执行，Host 读回结果前需 aclrtSynchronizeStream
```

输出为连续张量时（`IsContiguous` 为真），`l0op` 直接把 `normedOut` / `residualOutOut` 作为 `OP_OUTPUT` 启动 kernel，不做内部 `Alloc` 与 `ViewCopy`；仅当输出非连续时回退到「临时张量 + `ViewCopy`」。

shape、dtype、`rank ∈ [2, 8]`、`width == S * G`、前导维一致等约束由 ACLNN 前置层与 Tiling 校验，失败返回 `ACLNN_ERR_PARAM_INVALID`；`epsilon` 非正或非有限同样在前置层拒绝。

## Python 调用示例

使用仓库 `test/python_test/setup.py` 构建 `custom_ops_lib`，按同目录现有测试方式加载 `custom_ops`：

```python
import torch
import torch_npu
import custom_ops

R, S, G = 512, 4, 2560
W = S * G
dtype = torch.bfloat16

residual = torch.randn(R, W, dtype=dtype).npu()
output   = torch.randn(R, G, dtype=dtype).npu()
gate     = torch.randn(R, S, dtype=dtype).npu()
weight   = (torch.randn(W, dtype=dtype) * 0.5).npu()

normed, residual_out = custom_ops.fused_gated_inject_group_rms_norm_npu(
    residual, output, gate, weight, eps=1e-6, add_gamma_offset=True
)
# normed.shape == residual.shape == residual_out.shape
```

Python 封装会做前置检查、把四个输入 `contiguous()`、分配两个独立输出，再走两段式 ACLNN；`num_tokens == 0` 时直接返回空输出，不下发 kernel。也可直接调用 `custom_ops_lib.fused_gated_inject_group_rms_norm(...)`，可选参数与缺省值保持一致。

## 验证

仓内回归（100 条，覆盖 3 dtype、`S ∈ {1,2,4,8}`、`G ∈ {64,195,2560,3072,3584,4096,5120,8192}`、rank-3、空张量、非连续输入、确定性及非法入参）：

```bash
pytest -q test/python_test/test_fused_gated_inject_group_rms_norm.py
```

自验包（由任务书随附，按包内 `readme.md` 的步骤执行）：

```bash
# 66 条精度用例（16 固定 + 38 随机 + 12 组合边界）
python generate_data.py --suite all --overwrite

# 16 条性能用例
python generate_data.py --suite perf --overwrite
```

精度判定以 CPU `float64` 参考实现 `golden.py` 为基准，对 `normed` 与 `residual_out` 分别逐元素校验，采用生态混合容差：bf16 `rtol = atol = 2^-7`、fp16 `2^-8`、fp32 `2^-13`，逐元素匹配率 `>= 0.99` 且 `max_abs_error` 不超过 `max_abs_error_limit`。

性能验收为 16 条固定用例的阶梯式双基线（`torch_npu` 常规组合、`vllm-ascend` 单核融合），门槛为逐项 `>= 4.5×` / 平均 `>= 6.0×` 与逐项 `>= 1.50×` / 平均 `>= 1.80×`；本文档不给出实测结论，实测数据以 A3 上的自测报告为准。仓内 A2 环境（CANN 9.2.2）仅用于编译与功能预验证。

## 已知约束

- 仅支持连续 ND（非连续由 `AutoContiguous` 适配，但会引入额外的搬运开销，性能路径须由调用方保证连续）；
- `rank` 范围为 `[2, 8]`，不支持 0 维 Tensor；`epsilon` 与 `add_gamma_offset` 必须以属性标量传入；
- `epsilon` 转 FP32 后必须仍为有限正数（如 `1e-300` 会被拒绝）；
- 输入含 Inf/NaN 时行为不在保证范围内，有限性由调用方保证；
- 小 token 场景（`R` 远小于物理核数）并行度受限，ROW_FULL 只用 `R` 个核；
- `G = 8192` 在 bf16/fp16/fp32 下整行预算均超限，会走 SPLIT_D，`residual` 与 `output` 各读两遍；
- `G * sizeof(T) % 32 != 0` 时 `weight` 不常驻，每 token 逐 stream 读取；
- 目标硬件为 Atlas 800T A3（`ascend910_93`），`def` 仅注册该 SoC，其他平台未验证。

## 验证状态（2026-12-15，A3 预验证，非验收）

- 精度：66/66 用例全部通过（HiDevLab A3，CANN 9.2.0，torch/torch_npu 2.14.0）。
- 性能（A3 + CANN 9.2.0 + torch/torch_npu 2.14.0 实测）：16 条性能用例中 15 条双基线逐项达标，均值 `torch_npu ≈ 7.11×`、`vllm-ascend ≈ 1.93×`，超过 6.0× / 1.80× 门槛；`dim4096_t1024_h4` 为 1.38×，该例最小流量约 109 MB，本卡实测拷贝带宽上限 1272 GB/s，理论最快约 86.0 μs（1.41×），当前 87.9 μs 已达上限 98%，属带宽边界，需在更高带宽验收卡上复测。
- workspace：tiling 将 `workspaceSizes[0]` 置 0；A3 实测 `aclnnFusedGatedInjectGroupRmsNormGetWorkspaceSize` 对 16 条用例均返回 512 B，对应 kernel meta `opParaSize=96 B` 按 512 B 对齐的框架 tiling/op-para 缓冲，算子不申请任何与 `residual` 同尺度的中间缓冲（探测脚本 `run_memory.py --method direct`）。
