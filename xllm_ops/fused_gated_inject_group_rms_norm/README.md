# fused_gated_inject_group_rms_norm（xllm-ops 自定义算子）

> 目标仓：`xLLM-AI/xllm-ops`，目录 `xllm_ops/fused_gated_inject_group_rms_norm/`
> 目标硬件：Ascend Atlas 800T A3（`ascend910_93`）｜实测环境：CANN 9.2.1 / PyTorch 2.10.0+cpu / torch_npu 2.10.0.post7 / Python 3.12.16（2026-12-22，R13-S6 终态；主窗 host 22d458b6e46c、复验窗 host 1bcc978a0544）
> 当前状态（R13-S6 终态，2026-12-22）：Ascend Atlas 800T A3 编译安装并自验达标——精度 官方 66/66 PASS（verify_066.json sha16 `f96bc83490be7152`，VERIFY_EXIT=0）；性能 16/16 全过（vs torch_npu 均值 7.843×、vs vllm-ascend 均值 2.128×，n_pass 16/16，perf_report sha16 `689c53329cc5f5bf`）；ACLNN workspace 探针 7 模式全 0；报告与逐例证据见同仓 `task_submission/`。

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
- **workspace**：aclnn 两段式接口 `aclnnFusedGatedInjectGroupRmsNormGetWorkspaceSize` 返回 `*workspaceSize == 0`（R04 起归零；D05 探针 7 模式 WORKSPACESIZE_ACLNN=0、LAUNCH_RC=0、SYNC_ERR=0；空 tensor 返回 0）——见 `task_submission/4.1、4.2`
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
source <CANN安装目录>/opp/vendors/custom_xllm_math/bin/set_env.bash   # 本次实测环境 CANN 9.2.1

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
- 内存：ACLNN 实测 `*workspaceSize = 0`（7 模式全 0；见 `task_submission/4.1、4.2` 原件）。

## 5. 实测记录（2026-12-22，Ascend Atlas 800T A3 单卡，R13-S6 终态）

- 环境：CANN 9.2.1（V100R001C12SPC002B201）/ PyTorch 2.10.0+cpu / torch_npu 2.10.0.post7 / Python 3.12.16 / npu-smi 26.1.1；`ascend910_93`，单卡独占 `ASCEND_RT_VISIBLE_DEVICES=0`。
- 交付头：`op_kernel/fused_gated_inject_group_rms_norm.h` 20,416 B sha256前16 `3d8783d3961526cf`；`_base.h` 8,982 B `eca2634d1528827d`；`_pair.h` 9,617 B `abf73d220b4fa600`；`_split_d.h` 10,881 B `e8f1e0a43a349248`；`_tiling.cpp` 17,364 B `53d1f078660b5647`；`op_api/aclnn_fused_gated_inject_group_rms_norm.cpp` 10,542 B `02bd14bb4648c8d7`。
- 编译安装：`bash build.sh --pkg --ops="fused_gated_inject_group_rms_norm" --soc="ascend910_93"` → 三 kernel `.o` sha16 `0bb71a6909139612` / `84211fd0ae107c1d` / `9e018f2b554c6947`；vendor lib 87,984 B（INJ_HIT=15，GDN_HIT=0）。
- 精度：官方 66/66 PASS（`verify_066.json` 32,269 B，sha16 `f96bc83490be7152`，VERIFY_EXIT=0；`our_066.log` 4,973 B，sha16 `4bbbc60972924b25`）；pytest 回归 69/69 PASS；自造 6 边界例 6/6（非任务书门槛）。见 `task_submission/2.1_精度自验证报告.xlsx`、`2.2_精度自验证日志.log`。
- 性能：16/16 全过，n_pass 16/16；vs torch_npu 均值 7.843×（逐项 5.832–10.258×，逐项 ≥4.5× 共 16/16）；vs vllm-ascend 均值 2.128×（逐项 1.640–2.598×，逐项 ≥1.50× 共 16/16）；warmup 15 / iters 30，torch_npu.profiler kernel_details.csv Device Duration(us)；五跑复测均 16/16（7.840–7.851× / 2.127–2.130×）。见 `task_submission/3.1_性能自验证报告.xlsx`、`3.2_性能自验证日志.log`。
- 内存：ACLNN 直调探针 7 模式（wsmain / tail195_bf16 / wide8192_bf16 / tiny_fp16 / empty_bf16 / h8r2_bf16 / comb3d_h8_bf16）全 `WORKSPACESIZE_ACLNN=0`、`LAUNCH_RC=0`、`SYNC_ERR=0`（含空张量）。见 `task_submission/4.1_内存自验证报告.xlsx`、`4.2_内存自验证日志.log`。
- 口径：以上数值以 `task_submission/` 报告与同仓原始日志为准；未列项不写「已过」。

## 6. 许可

CANN Open Software License Agreement Version 2.0（同 xllm-ops 仓库）。