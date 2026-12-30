# tests 说明（fused_gdn_conv_qkv_gate）

## 1. 测试依赖的测试用例包

所有脚本通过 `--package-dir` 或环境变量 `FGDN_PACKAGE` 指向测试用例包目录（含 `case.json`、`op.json`、`generate_data.py`、`golden.py`、`inputs/`、`golden/`、`perf/perf_cases.json`）。本单对应目录：

```text
交付件\测试用例包\
```

无该目录时：`pytest` 的用例会被 skip；`verify_against_golden.py` / `bench_*.py` 需要显式 `--package-dir`。

## 2. 各脚本

| 脚本 | 运行环境 | 作用 |
|---|---|---|
| `test_fused_gdn_conv_qkv_gate.py` | CPU（自洽用例）+ A3（精度 66 条） | `test_golden_consistency_cpu`：抽 2 条最小用例验证 `golden/*.bin` 与 `golden.py` 公式逐 bit 一致；`test_accuracy_vs_golden_float64`：NPU 输出 vs float64 golden，混合容差判定 + `conv_cache_out` 逐位一致（无 NPU 自动 skip） |
| `verify_against_golden.py` | CPU | 给定 `actual/<case>/{q_out,k_out,v_out,g_out,beta_out,conv_cache_out}.bin`，与 `golden/` 逐例判定并输出 JSON |
| `bench_fused_gdn_conv_qkv_gate.py` | A3 | 16 条性能用例计时，输出每例 µs 与 vllm-ascend 基线加速比、双档是否达标 |
| `example_usage.py` | A3 | 最小调用示例（含 1 条原地 r==w 序列） |

## 3. 常用命令

```bash
# CPU（本机即可）：golden 自洽
FGDN_PACKAGE=.../测试用例包 python -m pytest -q tests/test_fused_gdn_conv_qkv_gate.py -s

# A3：66 条精度（AscendOpTest 之外的自测口径；两者判定容差相同）
FGDN_PACKAGE=.../测试用例包 python -m pytest -q tests/test_fused_gdn_conv_qkv_gate.py -s -k accuracy

# A3：16 条性能
python tests/bench_fused_gdn_conv_qkv_gate.py --package-dir .../测试用例包 --out logs/perf_report.json
```

## 4. 判定口径（任务书 §3.2 / §3.3）

| dtype | rtol | atol | matched_ratio≥ | max_abs 上限（或 32×ULP） | conv_cache_out |
|---|---:|---:|---:|---:|---|
| bfloat16 | 2^-7 | 2^-7 | 0.99 | 1e-1 | 精确一致（逐位） |
| float16 | 2^-8 | 2^-8 | 0.99 | 5e-2 | 精确一致（逐位） |
| float32 | 2^-13 | 2^-13 | 0.99 | 1e-2 | 精确一致（逐位） |

性能门槛（vs `vllm-ascend` 基线，`perf/perf_cases.json`）：
- 核心特化档（6 条：dec_b1/b4/b8/b16_d4096、mtp_b4_w4_d4096、mtp_b16_w4_d4096）：逐例 ≥18.0×，档内均值 ≥22.0×；
- 通用高吞吐档（10 条）：逐例 ≥4.0×，档内均值 ≥6.5×。

## 5. `compute_gate=false` 自造用例（官方 66 条未覆盖）

官方 66 条全部 `compute_gate=true`；上板时需另造至少 3 条（bf16/fp16/fp32 各 1）`compute_gate=false` 用例：g_out/beta_out 不判值，q/k/v 按混合容差、conv_cache_out 按逐位一致判定（CPU 参考返回 0 向量）。

已落盘（2026-12-18）：交付件\测试用例包\自造用例_compute_gate_false\（6 例：bf16×2 / fp16×2 / fp32×2，覆盖 offset/histpad/mixed_neg/K=5/Decode/MTP-short/原地），生成脚本 测试用例包\make_compute_gate_false_cases.py；CPU 契约验证 6/6 PASS（cpu_verify.log / cpu_verify_report.json）。跑法：python verify_cpu.py --package-dir <pkg>\自造用例_compute_gate_false；A3 上 FGDN_PACKAGE=<该目录> python -m pytest -q tests/test_fused_gdn_conv_qkv_gate.py -s -k accuracy。
