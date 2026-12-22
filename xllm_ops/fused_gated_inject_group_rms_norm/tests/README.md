# tests 说明（fused_gated_inject_group_rms_norm）

## 1. 测试依赖的测试用例包

所有脚本通过 `--package-dir` 或环境变量 `FGIGN_PACKAGE` 指向测试用例包目录（含 `case.json`、`op.json`、`generate_data.py`、`golden.py`、`inputs/`、`golden/`、`perf/perf_cases.json`）。本单对应目录：

```text
交付件\测试用例包\
```

无该目录时：`pytest` 的用例会被 skip；`verify_against_golden.py` / `bench_*.py` 需要显式 `--package-dir`。

## 2. 各脚本

| 脚本 | 运行环境 | 作用 |
|---|---|---|
| `test_fused_gated_inject_group_rms_norm.py` | CPU（自洽用例）+ A3（精度 66 条） | `test_golden_consistency_cpu`：抽 3 条最小用例验证 `golden/*.bin` 与 `golden.py` 公式逐 bit 一致；`test_accuracy_vs_golden_float64`：NPU 输出 vs float64 golden，混合容差判定（无 NPU 自动 skip） |
| `verify_against_golden.py` | CPU | 给定 `actual/<case>/{normed,residual_out}.bin`，与 `golden/` 按混合容差逐例判定并输出 JSON |
| `bench_fused_gated_inject_group_rms_norm.py` | A3 | 16 条性能用例计时，输出每例 µs 与双基线加速比、是否达标 |
| `example_usage.py` | A3 | 最小调用示例 |

## 3. 常用命令

```bash
# CPU（本机即可）：golden 自洽
FGIGN_PACKAGE=.../测试用例包 python -m pytest -q tests/test_fused_gated_inject_group_rms_norm.py -s

# A3：66 条精度（AscendOpTest 之外的自测口径；两者判定容差相同）
FGIGN_PACKAGE=.../测试用例包 python -m pytest -q tests/test_fused_gated_inject_group_rms_norm.py -s -k accuracy

# A3：16 条性能
python tests/bench_fused_gated_inject_group_rms_norm.py --package-dir .../测试用例包 --out logs/perf_report.json
```

## 4. 判定口径（任务书 §3.2 / §3.3）

| dtype | rtol | atol | matched_ratio≥ | max_abs 上限（或 32×ULP） |
|---|---:|---:|---:|---:|
| bfloat16 | 2^-7 | 2^-7 | 0.99 | 1e-1 |
| float16 | 2^-8 | 2^-8 | 0.99 | 5e-2 |
| float32 | 2^-13 | 2^-13 | 0.99 | 1e-2 |

性能门槛：vs `torch_npu` 逐例 ≥4.5×、均值 ≥6.0×；vs `vllm-ascend` 逐例 ≥1.50×、均值 ≥1.80×。