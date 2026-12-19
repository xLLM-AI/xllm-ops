# fused_gated_inject_group_rms_norm（xllm-ops 自定义算子）

> 目标仓：`xLLM-AI/xllm-ops`，目录 `xllm_ops/fused_gated_inject_group_rms_norm/`
> 目标硬件：Ascend Atlas 800T A3（`ascend910_93`）｜参考环境：CANN 9.1.0 / PyTorch 2.10.0 / torch_npu 2.10.0 / Python 3.12
> 当前状态：**2026-12-19 已上 A3 编译并全量自验：66/66 精度用例 PASS（A3 新核 .o sha16 f8a14031/68155aaf/f0c36f3d，lib 63b74e70）；性能与内存报告见 task_submission**。

## 1. 算子功能

单核融合「多流门控注入 + 逐流分组 RMSNorm（含 gamma 仿射）」：

```text
residual_out[t,h,:] = residual[t,h,:] + gate[t,h] * output[t,:]
normed[t,h,:]       = RMSNorm_group(residual_out[t,h,:]) * (weight[h,:] + (add_gamma_offset ? 1 : 0))
RMSNorm_group(x)    = x / sqrt(mean(x^2, dim=-1) + epsilon)
```

- `residual`: `[..., H*G]`，`output`: `[..., G]`，`gate`: `[..., H]`，`weight`: `[H*G]`
- 输出 `normed`、`residual_out`：与 `residual` 同形状同 dtype，**独立分配（非原地、非视图）**
- dtype：`FLOAT16` / `FLOAT32` / `BFLOAT16`（六张量必须同 dtype）
- 属性：`epsilon`（默认 `1e-6`，必须有限且 `> 0`）、`add_gamma_offset`（默认 `true`）
- **零 HBM workspace**：`aclnnFusedGatedInjectGroupRmsNormGetWorkspaceSize` 返回 `*workspaceSize == 0`
- 数值契约：输入 Cast 到 fp32 → 全程 fp32 计算 → 输出前单次 `Cast(RINT)`（三 dtype 同一契约）

## 2. 目录

```text
fused_gated_inject_group_rms_norm/
├── CMakeLists.txt                         # 转发 op_host/
├── README.md                              # 本文件
├── op_host/
│   ├── CMakeLists.txt                     # add_op_to_compiled_list / add_ops_compile_options / add_modules_sources
│   ├── fused_gated_inject_group_rms_norm_def.cpp        # OpDef（4 入 2 出 2 属性，3 dtype，ascend910_93）
│   ├── fused_gated_inject_group_rms_norm_infershape.cpp # InferShape / InferDataType
│   ├── fused_gated_inject_group_rms_norm_tiling.h       # TilingData 字段 + CompileInfo
│   ├── fused_gated_inject_group_rms_norm_tiling.cpp     # 校验 / TOKEN|PAIR|SPLIT_D 选择 / 切核 / tilingKey
│   ├── fused_gated_inject_group_rms_norm_error_log.h
│   └── op_api/
│       ├── fused_gated_inject_group_rms_norm.h/.cpp     # L0 封装 l0op::FusedGatedInjectGroupRmsNorm
│       └── aclnn_fused_gated_inject_group_rms_norm.h/.cpp # 两段式 aclnn 接口
├── op_kernel/
│   ├── fused_gated_inject_group_rms_norm.cpp            # 入口，按 tilingKey（9 个）分发
│   ├── fused_gated_inject_group_rms_norm_base.h         # DataCopyPad 封装 / Cast / ReduceSumRow / ComputeInvRms / GatedInject
│   ├── fused_gated_inject_group_rms_norm.h              # TOKEN 模式（modeKey=0）
│   ├── fused_gated_inject_group_rms_norm_pair.h         # PAIR 模式（modeKey=1，小 T 铺满核）
│   └── fused_gated_inject_group_rms_norm_split_d.h      # SPLIT_D 模式（modeKey=2，超宽 G 两遍零 workspace）
├── docs/zh/fused_gated_inject_group_rms_norm.md         # 设计文档（随 PR 提交）
└── tests/
    ├── README.md
    ├── test_fused_gated_inject_group_rms_norm.py        # pytest：CPU golden 自洽 + A3 66 条精度（无 NPU 自动 skip）
    ├── verify_against_golden.py                         # 实测输出 vs golden 混合容差校验器
    ├── bench_fused_gated_inject_group_rms_norm.py       # 16 条性能用例计时（profiler kernel_details.csv）
    └── example_usage.py                                 # 调用示例
```

## 3. 编译 / 安装 / 运行（A3 环境）

将本目录放到 `xllm-ops/xllm_ops/fused_gated_inject_group_rms_norm/`（`xllm_ops/CMakeLists.txt` 会自动发现带 `CMakeLists.txt` 的子目录，无需改动上层 CMake）。

```bash
# 仓库根目录
bash build.sh --pkg --ops="fused_gated_inject_group_rms_norm" --soc="ascend910_93"
./build_out/cann-ops-xllm-custom_linux-aarch64.run --quiet --nox11 --force
source /usr/local/Ascend/cann-9.1.0/opp/vendors/custom_xllm_math/bin/set_env.bash

# 另需在 test/python_test/RegisterOps.cpp 与 custom_ops.py 追加如下绑定（PR 时一并提交）：
#   std::tuple<at::Tensor, at::Tensor> fused_gated_inject_group_rms_norm_impl_npu(
#       const at::Tensor& residual, const at::Tensor& output, const at::Tensor& gate, const at::Tensor& weight,
#       double epsilon, bool add_gamma_offset) {
#     at::Tensor normed = at::empty_like(residual);
#     at::Tensor residual_out = at::empty_like(residual);
#     EXEC_NPU_CMD(aclnnFusedGatedInjectGroupRmsNorm,
#                  residual, output, gate, weight, epsilon, add_gamma_offset, normed, residual_out);
#     return std::make_tuple(normed, residual_out);
#   }

# 精度回归（66 条；需先把测试用例包路径通过环境变量给出）
FGIGN_PACKAGE=/path/to/测试用例包 python -m pytest -q tests/test_fused_gated_inject_group_rms_norm.py -s
```

`build/binary` 为增量目录：kernel 源码改动后先备份/移走旧 `build/binary` 再构建；正式出包必须把同 vendor 其它算子一起构建。

## 4. 实测口径

- 精度：66 条用例（16 固定 + 38 随机 + 12 组合边界），`normed`、`residual_out` 分别按混合容差判定（`rtol=atol=2^-7/2^-8/2^-13`，float32 2^-13；`matched_ratio>=0.99`，`max_abs_error <=` 常数上限或 32×ULP）。
- 性能：16 条固定用例，`msprof` / `torch_npu.profiler` `kernel_details.csv` 的 `Device Duration(us)`；vs `torch_npu` 逐例 ≥4.5×、均值 ≥6.0×；vs `vllm-ascend` 逐例 ≥1.50×、均值 ≥1.80×。
- 内存：`GetWorkspaceSize` 的 `*workspaceSize == 0`。

## 5. 首次上机检查清单（未完成项，不虚报）

1. `bisheng` 编译通过性：`TQue<QuePosition::VECIN, 2>` 与 `AllocTensor/DeQue<T>()` 模板写法、`WholeReduceSum<float,false>` 在 910_93（`__CCE_AICORE__ == 220`）下的实例化、`kernel` 侧 tiling 结构体可见性（参考 `add_gamma_add_rms_norm` 的构建方式，若报缺 tiling 头，按参考算子同样方式引入）。
2. `ReduceSumRow` 的 `work` 工作区大小与 `WholeReduceSum` 输出槽：首编后用 64/256/2560/8192 各 G 校验结果（`ComputeInvRms` 的 1-lane `Sqrt+Div`）。
3. `DataCopyPadExtParams` 右侧填充元素数上限：G=195（bf16 390 B）与 G=195（fp32 780 B）尾块行为。
4. 双缓冲流水（`double_buffer=1`）：v0.1 kernel 先按顺序 EnQue/DeQue 执行；首测后把 `(t,h)` 的 MTE2 预取与 V 计算重叠（软件流水）再测性能，以防首版即写流水线引入同步错误。
5. 性能达标若与 roofline 预估偏差大（>2×），优先排查：标量 `GetValue` 读 UB 的 `V_S` 同步开销（`ReduceSumRow` 部分和标量累加）、`weight` 重读是否命中 L2、PAIR 模式小 T 的表现。

## 6. 许可

CANN Open Software License Agreement Version 2.0（同 xllm-ops 仓库）。