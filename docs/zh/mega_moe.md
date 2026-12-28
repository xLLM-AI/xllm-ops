# MegaMoe

## 概述

`mega_moe` 是面向 MoE 层的融合算子，将 Dispatch、Linear1、激活、Linear2 与 Combine
融合到一个 kernel 中，并通过跨卡通信掩盖计算。本次从 `ops-transformer` 的
`mc2/mega_moe` 迁入 xllm-ops，作为一等算子维护（当前启用 Atlas A2/A3）。

## 来源与适配说明

- 源码来源：ops-transformer `mc2/mega_moe`（含 A2/A3 arch22 统一流水优化）。
- 目录名：`xllm_ops/megamoe_prefill_a3_glm5.3flash/`；算子注册名与 ACLNN 接口名保持 `MegaMoe` / `mega_moe` 不变。
- 构建入口：
  - A2/A3：`xllm_ops/megamoe_prefill_a3_glm5.3flash/op_kernel/mega_moe.cpp`（包含 `arch22/mega_moe.cpp`）。
  - Ascend 950 的 `arch35/arch35_92/arch92` 源码保留，待 xllm-ops 引入 ops-tensor 的
    blaze 头文件后再启用；当前 `ascend950` 仍由 `build_ops_transformer.sh` 从
    ops-transformer 子模块构建 `mega_moe`。
- 原实现中指向 ops-transformer `mc2/common/op_kernel` 的相对 include 改为按头文件名
  包含，由编译选项指向子模块的 `mc2/common/op_kernel`，与 xllm-ops 现有 mc2 算子
  （如 `alltoall_gate_matmul`）复用 `mc2_common.cmake` 的方式一致。
- `build_ops_transformer.sh` 仅在纯 A2/A3 构建时过滤 `mega_moe`，避免同一算子同时由
  `custom_transformer` 与 `custom_xllm_math` 两个 vendor 提供；A5 以及同时包含 A5 的
  混合 SoC 构建仍由子模块提供（此时 xllm-ops 一等算子不参与该次构建）。
- `cmake/func.cmake` 修复：仅选择 `aclnn_inner` 算子时（如 `-n megamoe_prefill_a3_glm5.3flash`），
  opbuild 不生成默认组 `aic-<soc>-ops-info.ini`，不再将其作为硬依赖。

## 支持产品

| 产品 | 本 PR 中的构建来源 |
| --- | --- |
| Atlas A2 系列 | xllm-ops 一等算子 `xllm_ops/megamoe_prefill_a3_glm5.3flash` |
| Atlas A3 系列 | xllm-ops 一等算子 `xllm_ops/megamoe_prefill_a3_glm5.3flash` |
| Ascend 950PR/950DT | 仍由 ops-transformer 子模块构建 |

## 构建

```bash
cd /path/to/xllm-ops
bash build.sh -c ascend910_93 --no-build-flash --no-build-transformer -n megamoe_prefill_a3_glm5.3flash
```

需要先初始化 `third_party/ops-transformer`、`third_party/catlass` 等子模块。
完整算子说明、输入输出与约束见 [`xllm_ops/megamoe_prefill_a3_glm5.3flash/README.md`](../../xllm_ops/megamoe_prefill_a3_glm5.3flash/README.md)。

## 当前验证记录

- Ascend A3（ascend910_93）CANN 9.1.0 容器 `xllm_perf` 编译通过，生成 32 个
  kernel bin；`libcust_opapi.so` 导出 `aclnnMegaMoe`、`aclnnMegaMoeGetWorkspaceSize`、
  `aclnnInnerMegaMoe`、`aclnnInnerMegaMoeGetWorkspaceSize`。
- 安装包在临时目录安装后包含 `MegaMoe` op info、32 组 kernel `.o/.json` 与布局头。
- Ascend 950 的一等算子构建未启用：arch35 kernel 依赖的 `blaze/gemm/...` 头文件
  来自 ops-tensor，xllm-ops 当前子模块不包含该仓库；A5 继续走子模块构建。
- 由于测试时 16 张 NPU 均被其他任务占用，端到端精度/性能回归待 NPU 空闲后补充。
