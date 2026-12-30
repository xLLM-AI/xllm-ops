# fused_gdn_conv_qkv_gate（FusedGdnConvQkvGate）

> 目标平台：Ascend Atlas 800T A3（`Ascend910_93`）｜ACLNN 两段式｜极小系统辅助 workspace（512 B，无同尺度中间缓冲）
> 状态：**v0.2 终态（2026-12-25 A3 实机验收通过）**——官方 66 例精度 66/66 PASS、自造 6 例 6/6 PASS；性能 16/16 PASS（core 档均值 30.09×、general 档均值 9.53×，`pass_all=true`）；workspace 取证与负例/边界检查 `rc=0`。

## 1. 功能

单次 ACLNN 核函数端到端完成 Gated-DeltaNet（GDN）线性注意力前端：

1. 变长打包 `qkv [T, conv_dim]` 的短程因果卷积（`kernel_size` taps，前缀取自 `conv_cache[read_idx]` 的 `[cache_col_offset, cache_col_offset+conv_dim)` 列区间，冷启动/读槽位为 -1 时前缀为零）+ SiLU（fp32 域）；
2. 切分写出 `q_out [T, key_dim]`、`k_out [T, key_dim]`、`v_out [T, value_dim]`；
3. 把每条序列最新 `kernel_size-1` 行（dtype 原值）就地写回 `conv_cache[write_idx]` 同列区间；`cache_hist > kernel_size-1` 时多余尾行清零；未写槽位与区间外列不动；
4. `compute_gate=true` 时计算 `g_out = -exp(a_log) * softplus(a + dt_bias)`、`beta_out = sigmoid(b)`（fp32 域）。

精度与语义以任务包 `golden.py`（`calc_reference_float64`）为唯一基准；设计细节见 `docs/zh/fused_gdn_conv_qkv_gate.md`。

## 2. 编译与安装（A3 环境，CANN 9.2.1）

```bash
# 在 xllm-ops 仓库根目录（A3 上实际使用命令）
source /workspace/env_a3.sh
cd /workspace/xllm-ops
bash build.sh -c ascend910_93 -n fused_gdn_conv_qkv_gate \
    --build-dir=/workspace/xllm-ops/build \
    --no-build-transformer --no-build-flash
# 安装后加载环境
source /usr/local/Ascend/ascend-toolkit/set_env.sh
```

> 改内核后需清 `build/binary/ascend910_93/gen/fused_gdn_conv_qkv_gate_*.done` 与旧 `gen/FusedGdnConvQkvGate*`、`bin/fused_gdn_conv_qkv_gate` 再编（增量构建不会自动重编内核）。

## 3. 调用（ACLNN / Python）

C API：

```cpp
#include "aclnn_fused_gdn_conv_qkv_gate.h"
uint64_t ws = 0; aclOpExecutor* exec = nullptr;
aclnnFusedGdnConvQkvGateGetWorkspaceSize(
    qkv, convWeight, convCache, cuSeqlens, convReadIndices, convWriteIndices, initialState,
    a, b, aLog, dtBias, keyDim, valueDim, /*computeGate=*/true, /*cacheColOffset=*/0,
    qOut, kOut, vOut, gOut, betaOut, /*convCacheOutOut=*/convCache,  // 原地别名：同一张量
    &ws, &exec);
aclnnFusedGdnConvQkvGate(nullptr, ws, exec, stream);
```

Python 调用示例见 `tests/example_usage.py`（`custom_ops.fused_gdn_conv_qkv_gate_npu(...)`，返回 6 个输出，`conv_cache_out` 与输入 `conv_cache` 同一存储）。

## 4. 自验

```bash
# 运行环境（A3）
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export PATH=/usr/local/python3.12.16/bin:$PATH
export IMPL_DIR=/workspace/xllm-ops/xllm_ops/fused_gdn_conv_qkv_gate
export FGDN_ROOT=/workspace/fgdn PYTHONPATH=/workspace/fgn_pytest ASCEND_RT_VISIBLE_DEVICES=0

# 1) 精度：官方 66 例 + 自造 compute_gate=false 6 例（实机实测 66/66 + 6/6 PASS）
bash 上机包/10_accuracy.sh

# 2) 性能：16 例（warmup 20 / iters 100；实测 16/16 PASS，pass_all=true）
python3 上机包/20_bench.py --package-dir pkg --warmup 20 --iters 100 --out results/perf_report.json

# 3) workspace / 负例边界 / 性能 / 打包 四关
bash run_d04_four_r3.sh
```

也可单独运行仓库内脚本：

```bash
python tests/verify_against_golden.py --package-dir <测试用例包目录> --actual-dir <actual 目录> --out verify_066.json
FGDN_PACKAGE=<测试用例包目录> python -m pytest -q tests/test_fused_gdn_conv_qkv_gate.py -s -k accuracy
python tests/bench_fused_gdn_conv_qkv_gate.py --package-dir <测试用例包目录> --warmup 20 --iters 100 --out logs/perf_report.json
```

## 5. 目录

```text
CMakeLists.txt
README.md
docs/zh/fused_gdn_conv_qkv_gate.md        算子设计文档（含 v0.2 实施补充与终态实测）
op_host/                                  原型/推导/tiling/ACLNN 接口（含 op_api/）
op_kernel/                                Ascend C kernel：
  fused_gdn_conv_qkv_gate_base.h          公共 dtype 泛型 / DataCopyPad 封装 / StoreFlatF32
  fused_gdn_conv_qkv_gate_general.h       GENERAL 流式并行路径（按 token 切块并行）
  fused_gdn_conv_qkv_gate_latency.h       LATENCY 低延迟路径（纯单 token decode）
  fused_gdn_conv_qkv_gate_kernel.h        通用路径主流程 + gate 子程序
  fused_gdn_conv_qkv_gate.cpp             入口 + TILING_KEY_IS 分支
tests/                                    pytest、对拍、性能、示例
```

## 6. 实现要点（v0.2）

- **选路**：tiling 仅在 `totalTokens <= numSeqs`（每序列 1 token 的纯 decode）走 LATENCY 路径，其余（含 MTP `w4`、短变长、Prefill）走 GENERAL 流式并行路径。
- **同步**：`--cce-auto-sync=off` 编译模式下所有 V→MTE3/MTE2 依赖必须显式 `PipeBarrier<PIPE_ALL>()`（`StoreFlatF32` 入口、`ZeroLocalT` 末尾），否则通用路径精度不通过。
- **实测结果（2026-12-25，host 408cd11fe2c8）**：精度 66/66 + 6/6；性能 16/16（core 30.09× / general 9.53×）；workspace 15_rc=0；负例边界 16_rc=0。
- **已知限制**：峰值 HBM 增量未实测；ACLNN `GetWorkspaceSize` 返回 512 B 系统辅助空间（任务书允许的极小辅助空间，无同尺度中间缓冲）；读写槽位合法性由调用方保证。

---

## v0.1.1 首编校正（2026-12-18，历史记录）

- 已按设计 §7 与逐行走查完成首编前校正 12 项：base.h 引入独立 scratchT_ staging 区；kernel.h 修正前缀索引（len+h）、零前缀 UB 清零、写回主核规则、门控仅在 c0==0 写、删除未用 t16 与占位 MacTap；kernel 入口展开 K=1..8 × 3 dtype × 2 path × gate 0/1 共 96 个 TILING_KEY_IS；tiling.cpp UB 预算与 kernel 实耗统一并加 Tb>=hist / C>=Hv 校验。
- 后续 A3 首编与终态验证见上文 v0.2 状态。