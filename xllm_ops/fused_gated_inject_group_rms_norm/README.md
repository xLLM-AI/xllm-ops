# fused_gated_inject_group_rms_norm（xllm-ops 自定义算子）

> 目标仓：`xLLM-AI/xllm-ops`，目录 `xllm_ops/fused_gated_inject_group_rms_norm/`
> 目标硬件：Ascend Atlas 800T A3（`ascend910_93`）｜实测环境：CANN 9.2.1 / PyTorch 2.10.0+cpu / torch_npu 2.10.0.post7 / Python 3.12.16（2026-12-19，host f6bbda2af718；构建目录 build_fgn）
> 当前状态：2026-12-19 已在 Ascend Atlas 800T A3 完成编译安装与自验；精度 官方 66/66 PASS（verify_066.json sha16 `e0d25595bb1b5ea8`）+ 自造 6 边界例 6/6 PASS（verify sha16 `8f3296b31487cabc`，g=1/7/63/65/193/8192）+ 负例 6 例 6/6 PASS（neg6_D03）——72/72 全绿、另附 6 负例；性能 16 例实测未达门限 0/16；内存 ACLNN 实测 workspace 512 B（非 0，照实）；报告与逐例证据见同仓 `task_submission/`。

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
- **workspace**：aclnn 两段式接口 `aclnnFusedGatedInjectGroupRmsNormGetWorkspaceSize` 实测返回 512 B（非空输入恒定、不随规模增长；源码字面为 0，属两段式框架恒定开销；空 tensor 返回 0）——照实见 `task_submission/4.1、4.2`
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
- 内存：ACLNN 实测 `*workspaceSize = 512 B`（非 0；恒定 ≤512 B，不随规模增长；见 `task_submission/4.1、4.2` 原件）。

## 5. 实测记录（2026-12-19，Ascend Atlas 800T A3 单卡）

- 环境：CANN 9.2.1 / PyTorch 2.10.0+cpu / torch_npu 2.10.0.post7 / Python 3.12.16；构建目录 `build_fgn`；`ascend910_93`。
- 编译安装：`bash build.sh --pkg --ops="fused_gated_inject_group_rms_norm" --soc="ascend910_93"` 构建安装包并装入；新核三 `.o` sha16 `f8a14031` / `68155aaf` / `f0c36f3d`，libcust_opapi `63b74e70`，包 `5367b29f`（688,501 B）。
- 精度：官方 66/66 PASS（`verify_066.json` 32,269 B，sha16 `e0d25595bb1b5ea8`）；自造 6 边界例 6/6 PASS（verify sha16 `8f3296b31487cabc`，g=1/7/63/65/193/8192）；负例 6 例 6/6 PASS（neg6_D03）→ **66/66 + 自造 6/6 + 边界 6/6（72/72 全绿，另附 6 负例）**；pytest 回归 69/69 PASS。逐例证据见 `task_submission/2.1_精度自验证报告.xlsx`、`2.2_精度自验证日志.log`。
- 性能：16 例 bench 已实测，**未达门限 0/16**；mean vs torch_npu 3.445×，mean vs vllm-ascend 0.935×（门限 4.5× / 1.50×）。见 `task_submission/3.1_性能自验证报告.xlsx`、`3.2_性能自验证日志.log`。
- 内存：ACLNN 直调探针实测非空输入 `*workspaceSize = 512 B`（非 0；G=195/2560/8192、T=1/64 均 512，恒定不随规模增长；空 tensor 0）；判词「不通过（实测 512 B 非 0）」照实写，见 `task_submission/4.1_内存自验证报告.xlsx`、`4.2_内存自验证日志.log`。
- 口径：以上数值以 `task_submission/` 报告与同仓原始日志为准；未列项不写「已过」。
## 6. 许可

CANN Open Software License Agreement Version 2.0（同 xllm-ops 仓库）。