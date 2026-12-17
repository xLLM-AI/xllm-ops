# FusedGatedInjectGroupRmsNorm（Ascend Atlas 800T A3）

面向多流超连接（Hyper-Connections / mHC）大语言模型架构的 Ascend C + ACLNN 融合算子，在单次 AI Core 核函数调用与严格零额外 HBM workspace（`workspaceSize == 0`）约束下端到端完成多路残差门控注入与逐流独立分组 RMSNorm：

```text
combined[t, h, g]     = fp32(residual[t, h, g]) + fp32(gate[t, h]) * fp32(output[t, g])
residual_out[t, h, g] = cast<T>(combined[t, h, g])
inv_rms[t, h]         = rsqrt(mean_g(combined[t, h, g]^2) + epsilon)
gamma[h, g]           = add_gamma_offset ? (fp32(weight[h, g]) + 1.0) : fp32(weight[h, g])
normed[t, h, g]       = cast<T>((combined[t, h, g] * inv_rms[t, h]) * gamma[h, g])
```

## 核心特性

- **支持硬件**：Ascend Atlas 800T A3（`Ascend910_93`，`DAV_2201`），兼容 `Ascend910B`。
- **支持数据类型**：`BFLOAT16`、`FLOAT16`、`FLOAT32`（输入与输出统一 dtype；内部门控注入、平方和归约、倒数平方根与仿射缩放均在 FP32 完成）。
- **动态 Shape 与全量程覆盖**：支持任意 `rank >= 2`、非 2 的幂隐藏维（`2560/3072/3584/5120`）、非 32B 对齐尾部（如 `195`）、超宽维度（`8192+`）、空张量（`num_tokens == 0`）及非连续视图（`AutoContiguous`）。
- **严格零额外 HBM Workspace**：全路径返回 `workspaceSize == 0`。
- **四模式自适应核路由**：
  - Mode 0（`10/20/30`）：FP32 预偏移 `gamma` 常驻 UB + `output[t]` 跨流复用 + 批量 `gate` 预取 + 二分 `Add`/`BlockReduceSum` 归约 + 纯向量 `Brcb` 广播 + 三级双缓冲流水重叠；
  - Mode 1（`11/31`）：原始 16-bit `weight` 常驻 UB（覆盖 `dim5120_t512_h4`）；
  - Mode 2（`12/22/32`）：流式权重 + `(token, stream)` 行切分（覆盖低并发 Decode/MTP 与 `G=8192` 16-bit 单遍）；
  - Mode 3（`13/23/33`）：零 Workspace 两遍 Split-G 兜底路径（覆盖 FP32 `G=8192` 及任意超宽维）。

## 编译与安装

```bash
source /usr/local/Ascend/cann/set_env.sh
bash build.sh -c ascend910_93 -n fused_gated_inject_group_rms_norm --no-build-transformer --no-build-flash
bash build/cann-ops-xllm-custom_linux-aarch64.run --quiet
export LD_LIBRARY_PATH=${ASCEND_HOME_PATH}/opp/vendors/custom_xllm_math/op_api/lib:${LD_LIBRARY_PATH}
```

## C++ ACLNN 调用示例

```bash
OPP=${ASCEND_HOME_PATH}/opp/vendors/custom_xllm_math
A=${ASCEND_HOME_PATH}/aarch64-linux
g++ -O2 -std=c++17 xllm_ops/fused_gated_inject_group_rms_norm/examples/test_aclnn_fused_gated_inject_group_rms_norm.cpp \
  -o test_aclnn_fgi -I${OPP}/op_api/include -I${A}/include \
  -L${A}/lib64 -L${OPP}/op_api/lib -Wl,-rpath,${OPP}/op_api/lib -Wl,-rpath,${A}/lib64 \
  -lcust_opapi -lopapi -lnnopbase -lascendcl -lpthread
ASCEND_RT_VISIBLE_DEVICES=0 ./test_aclnn_fgi
```

## 设计与自验文档

- 设计文档：`docs/design.md`
- 英文说明：`README_en.md`
