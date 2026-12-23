# FusedGatedInjectGroupRmsNorm

Single-kernel, **strictly zero-workspace (`workspaceSize == 0 B`)**, pure-vector (`KERNEL_TYPE_AIV_ONLY`) Ascend C + ACLNN operator fusing multi-stream gated residual injection (`GatedResidual.inject`) and per-group additive-gamma RMSNorm (`GroupRMSNorm`) for **Ascend Atlas 800T A3** (`ascend910_93`), Atlas A2 (`ascend910b`), and Atlas A5 (`ascend950`).

## Semantics

Given:
- `residual`: `[*batch, S * G]` (`BF16` / `FP16` / `FP32`, any rank `>= 2`)
- `output`: `[*batch, G]` (same dtype, broadcast across all `S` streams)
- `gate`: `[*batch, S]` (same dtype)
- `weight`: `[S * G]` (same dtype)
- `epsilon`: optional `float` (default `1e-6`, validated strictly `> 0` and finite)
- `add_gamma_offset`: optional `bool` (default `true`)

For each token `t`, stream `s in [0, S)`, and hidden index `d in [0, G)`:
```text
r[t, s, d]            = fp32(residual[t, s, d]) + fp32(gate[t, s]) * fp32(output[t, d])
residual_out[t, s, d] = cast_T(r[t, s, d])
inv_rms[t, s]         = rsqrt(mean_d(r[t, s, d]^2) + epsilon)
gamma_eff[s, d]       = (1.0 + fp32(weight[s, d])) if add_gamma_offset else fp32(weight[s, d])
normed[t, s, d]       = cast_T(r[t, s, d] * inv_rms[t, s] * gamma_eff[s, d])
```

## Supported Platforms

- **Ascend Atlas 800T A3** (`ascend910_93`, verified on `Ascend910_9382`, CANN `9.1.0`)
- Ascend Atlas A2 (`ascend910b`)
- Ascend Atlas A5 (`ascend950`)

## Build & Install

```bash
source /usr/local/Ascend/cann-9.1.0/bin/setenv.bash

# 1) Single-op build and install (generates cann-ops-xllm-custom_linux-aarch64.run)
bash build.sh -n fused_gated_inject_group_rms_norm -c "ascend910_93" \
  --no-build-transformer --no-build-flash

# 2) Load custom OPP environment
source /usr/local/Ascend/cann-9.1.0/opp/vendors/custom_xllm_math/bin/set_env.bash

# 3) Build & install Python extension (custom_ops_lib)
cd test/python_test && bash build_and_run.sh && cd ../..
```

## Usage Examples

### Python (`custom_ops`)

See runnable example [`examples/example_fused_gated_inject_group_rms_norm.py`](./examples/example_fused_gated_inject_group_rms_norm.py):

```bash
python3 xllm_ops/fused_gated_inject_group_rms_norm/examples/example_fused_gated_inject_group_rms_norm.py
```

```python
import custom_ops

normed, residual_out = custom_ops.fused_gated_inject_group_rms_norm_npu(
    residual, output, gate, weight,
    epsilon=1e-6, add_gamma_offset=True,
)
```

### C++ ACLNN (`aclnnFusedGatedInjectGroupRmsNorm`)

Two-stage ACLNN call (`aclnnFusedGatedInjectGroupRmsNormGetWorkspaceSize` + `aclnnFusedGatedInjectGroupRmsNorm`, with `workspaceSize == 0`), demonstrated in `test/cpp_test/fused_gated_inject_group_rms_norm_bench.cpp`.

## Validation

```bash
export ASCEND_RT_VISIBLE_DEVICES=0

# 1) Repo pytest unit tests & benchmark
pytest -q test/python_test/test_fused_gated_inject_group_rms_norm.py
python3 test/python_test/bench_fused_gated_inject_group_rms_norm.py

# 2) Standalone C++ ACLNN verification & mssanitizer check
OPP=/usr/local/Ascend/cann-9.1.0/opp/vendors/custom_xllm_math
A=/usr/local/Ascend/cann-9.1.0/aarch64-linux
g++ -O2 -std=c++17 test/cpp_test/fused_gated_inject_group_rms_norm_bench.cpp -o /tmp/rms_cpp_bench \
  -I$OPP/op_api/include -I$A/include -L$A/lib64 -L$OPP/op_api/lib \
  -Wl,-rpath,$OPP/op_api/lib -Wl,-rpath,$A/lib64 \
  -lcust_opapi -lopapi -lnnopbase -lascendcl -lpthread
/tmp/rms_cpp_bench
mssanitizer --tool=memcheck /tmp/rms_cpp_bench
```

## Measured Results (Ascend Atlas 800T A3, CANN 9.1.0)

- **Accuracy and robustness**: **66/66** accuracy cases vs FP64 reference (`matched_ratio=1.0`, incl. non-aligned `G=195` & ultra-wide `G=8192` Split-D), **14/14** engineering/4D/Split-D determinism/invalid-`epsilon` checks, **5/5** standalone C++ ACLNN, **27/27** pytest.
- **Performance (16 benchmark cases, `AI_VECTOR_CORE`, peak **1551.1 GB/s**)**:
  - vs `torch_npu` composite: **6.03x ~ 10.79x** vs reference implementation (avg **8.12x**) / **6.01x ~ 9.05x** vs on-device (avg **7.06x**).
  - vs `vllm-ascend` Triton fused: **1.73x ~ 2.57x** vs reference implementation (avg **2.20x**) / **1.73x ~ 2.62x** vs on-device (avg **2.19x**).
- **Memory and safety**: Strictly **`workspaceSize == 0 B`** across all shapes (including `G=8192` Split-D), 0-byte leak over 20 iterations, dual-stream **6/6 passed**.
- **MindStudio Sanitizer (`mssanitizer --tool=memcheck`)**: 10/10 kernel launches (`decode_t1`/`unaligned_g195`/`prefill_t256`/`prefill_t1024` [`SINGLE_PASS_DB`] 及 `wide_g8192` [`SPLIT_D`]) `No error detected.`
