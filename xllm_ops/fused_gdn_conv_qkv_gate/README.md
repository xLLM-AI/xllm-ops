# FusedGdnConvQkvGate

Single-kernel, **strictly zero-workspace (`workspaceSize == 0 B`)**, pure-vector (`KERNEL_TYPE_AIV_ONLY`) Ascend C + ACLNN operator fusing Gated DeltaNet (GDN) depthwise causal Conv1d (with sparse indexed state cache read/write and optional column-offset slicing), SiLU activation, contiguous `Q/K/V` split, and per-head decay/beta gating (`g`, `beta`) for **Ascend Atlas 800T A3** (`ascend910_93`), Atlas A2 (`ascend910b`), and Atlas A5 (`ascend950`).

## Semantics

Given packed projection `qkv` `[T, D]` (`D = 2 * key_dim + value_dim`), depthwise causal weights `conv_weight` `[K, D]` (`1 <= K <= 8`), sparse cache pool `conv_cache` `[num_slots, cache_hist, cache_stride]` (`cache_hist >= K - 1` when `T > 0` or `num_seqs > 0`; `cache_hist >= 0` when `T == 0 && num_seqs == 0`; `cache_col_offset + D <= cache_stride`), cumulative sequence boundaries `cu_seqlens` `[num_seqs + 1]` (`int32`), per-sequence `conv_read_indices` / `conv_write_indices` `[num_seqs]` (`int32`, `-1` supported), `initial_state` `[num_seqs]` (`bool`), and gating inputs `a`, `b` `[T, Hv]` (`0 <= Hv <= 1024`) with FP32 parameters `a_log`, `dt_bias` `[Hv]`:

1. **Causal Conv1d + SiLU + Split (`Q/K/V`)**:
   - For each sequence `s` covering tokens `[start_s, end_s)` with length `L_s`:
     - History taps `[0 .. K-2]` are loaded from `conv_cache[conv_read_indices[s], :, cache_col_offset : cache_col_offset + D]` when `initial_state[s]` is `True` and `conv_read_indices[s] >= 0`, otherwise zero-initialized.
     - Depthwise causal convolution is accumulated in FP32, passed through `SiLU(x) = x / (1 + exp(-x))`, cast back to the input dtype (`BF16` / `FP16` / `FP32`), and directly written to contiguous `q_out` `[T, key_dim]`, `k_out` `[T, key_dim]`, `v_out` `[T, value_dim]`.
     - Final `K - 1` pre-conv history rows are written back to `conv_cache_out[conv_write_indices[s], :, cache_col_offset : cache_col_offset + D]` (when `conv_write_indices[s] >= 0`, strictly preserving all untouched slots and out-of-slice columns).
2. **Per-Head Gating (`g_out`, `beta_out`)**:
   - When `compute_gate=True`:
     - `g_out[t, h]    = cast_T(-exp(a_log[h]) * softplus(fp32(a[t, h]) + dt_bias[h]))`
     - `beta_out[t, h] = cast_T(sigmoid(fp32(b[t, h])))`
   - When `compute_gate=False`: `g_out` and `beta_out` are deterministically zero-filled (`0.0`).

## Supported Platforms

- **Ascend Atlas 800T A3** (`ascend910_93`, verified on `Ascend910_9382`, CANN `9.1.0`)
- Ascend Atlas A2 (`ascend910b`)
- Ascend Atlas A5 (`ascend950`)

## Build & Install

```bash
source /usr/local/Ascend/cann-9.1.0/bin/setenv.bash

# 1) Single-op build and install (generates cann-ops-xllm-custom_linux-aarch64.run)
bash build.sh -n fused_gdn_conv_qkv_gate -c "ascend910_93" \
  --no-build-transformer --no-build-flash

# 2) Load custom OPP environment
source /usr/local/Ascend/cann-9.1.0/opp/vendors/custom_xllm_math/bin/set_env.bash

# 3) Build & install Python extension (custom_ops_lib)
cd test/python_test && bash build_and_run.sh && cd ../..
```

## Usage Examples

### Python (`custom_ops`)

See runnable example [`examples/example_fused_gdn_conv_qkv_gate.py`](./examples/example_fused_gdn_conv_qkv_gate.py):

```bash
python3 xllm_ops/fused_gdn_conv_qkv_gate/examples/example_fused_gdn_conv_qkv_gate.py
```

```python
import custom_ops

q_out, k_out, v_out, g_out, beta_out, conv_cache_out = (
    custom_ops.fused_gdn_conv_qkv_gate_npu(
        qkv, conv_weight, conv_cache, cu_seqlens,
        conv_read_indices, conv_write_indices, initial_state,
        a, b, a_log, dt_bias,
        key_dim=1024, value_dim=2048,
        compute_gate=True, cache_col_offset=0, inplace_cache=True,
    )
)
```

### C++ ACLNN (`aclnnFusedGdnConvQkvGate`)

Two-stage ACLNN call (`aclnnFusedGdnConvQkvGateGetWorkspaceSize` + `aclnnFusedGdnConvQkvGate`, with `workspaceSize == 0`), demonstrated in `test/cpp_test/fused_gdn_conv_qkv_gate_bench.cpp`.

## Validation

```bash
export ASCEND_RT_VISIBLE_DEVICES=0

# 1) Repo pytest unit tests & benchmark
pytest -q test/python_test/test_fused_gdn_conv_qkv_gate.py
python3 test/python_test/bench_fused_gdn_conv_qkv_gate.py

# 2) Standalone C++ ACLNN verification & mssanitizer check
OPP=/usr/local/Ascend/cann-9.1.0/opp/vendors/custom_xllm_math
A=/usr/local/Ascend/cann-9.1.0/aarch64-linux
g++ -O2 -std=c++17 test/cpp_test/fused_gdn_conv_qkv_gate_bench.cpp -o /tmp/gdn_cpp_bench \
  -I$OPP/op_api/include -I$A/include -L$A/lib64 -L$OPP/op_api/lib \
  -Wl,-rpath,$OPP/op_api/lib -Wl,-rpath,$A/lib64 \
  -lcust_opapi -lopapi -lnnopbase -lascendcl -lpthread
/tmp/gdn_cpp_bench
mssanitizer --tool=memcheck /tmp/gdn_cpp_bench
```

## Measured Results (Ascend Atlas 800T A3, CANN 9.1.0)

- **Accuracy and robustness**: **66/66** accuracy cases vs FP64 reference (`matched_ratio=1.0`, `conv_cache_out` exact `0.0` err), **15/15** engineering/invalid-input checks + **4/4** boundary probes, **5/5** standalone C++ ACLNN, **33/33** pytest.
- **Performance (16 benchmark cases, `AI_VECTOR_CORE`)**:
  - Core tier (6 Decode/MTP): **24.12x ~ 37.95x** vs reference implementation (avg **30.60x**, `dec_b8=9.39 us`) / **24.63x ~ 38.53x** vs on-device (avg **31.11x**).
  - General tier (10 Prefill/Varlen/Wide): **4.91x ~ 15.95x** vs reference implementation (avg **8.21x**) / **5.10x ~ 16.65x** vs on-device (avg **8.51x**).
- **Memory and safety**: Strictly **`workspaceSize == 0 B`** across all shapes, 0-byte leak over 20 iterations, dual-stream **6/6 passed**.
- **MindStudio Sanitizer (`mssanitizer --tool=memcheck`)**: 10/10 kernel launches (`dec_b1`/`dec_b16`/`mtp_b4`/`prefill_t256`/`prefill_t1024`) `No error detected.`
