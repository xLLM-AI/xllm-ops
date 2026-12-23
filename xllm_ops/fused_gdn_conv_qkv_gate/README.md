# FusedGdnConvQkvGate on Ascend Atlas 800T A3

This ACLNN operator fuses causal depthwise convolution, SiLU, Q/K/V output
writes, the two gate projections and in-place history updates in one kernel
launch. The target is `ascend910_93`. The validation environment used CANN
9.1.0 and Python 3.12.

## Interface

Use contiguous ND tensors. Let T be the packed token count, S the sequence
count, D = 2 × key_dim + value_dim, K the convolution width and H the number
of value heads.

| Input | Shape | Type |
|---|---|---|
| qkv, conv_weight | [T, D], [K, D] | BF16, FP16 or FP32 |
| conv_cache | [slots, history, stride] | Same as qkv |
| cu_seqlens | [S + 1] | INT32 |
| conv_read_indices, conv_write_indices | [S] each | INT32 |
| initial_state | [S] | BOOL |
| a, b | [T, H] each | Same as qkv |
| a_log, dt_bias | [H] each | FP32 |

Supply `key_dim`, `value_dim`, `compute_gate` and `cache_col_offset`.
K ranges from 1 to 8. History must cover at least K − 1 rows and stride
must cover the D columns starting at cache_col_offset.

The first five outputs use the input type. Q and K have shape [T, key_dim],
V has shape [T, value_dim], and both gates have shape [T, H]. With gating
enabled, the FP32 gate expressions are `g = -exp(a_log) * softplus(a + dt_bias)`
and `beta = sigmoid(b)`. Ignore both gate outputs when gating is disabled.

Pass the same allocation for conv_cache and conv_cache_out. A negative read
index or false initial_state selects zero history. A write index of −1 skips
the update. Empty sequences leave the cache unchanged. Each nonempty sequence
writes the final K − 1 input rows, including any required prefix, and clears
the remaining history rows only in the selected columns. A sequence may read
and write the same slot. Callers must prevent conflicts across sequences.

## Build and run

From the repository root, load the CANN environment and choose an idle device.
Use a fresh work directory for each installation.

```bash
set -eo pipefail
source /usr/local/Ascend/cann-9.1.0/set_env.sh
WORK=$(mktemp -d "$HOME/fgd.XXXXXXXX")
cd xllm_ops
bash build.sh --pkg --soc=ascend910_93 --ops=fused_gdn_conv_qkv_gate
mkdir "$WORK/install"
bash build_out/cann-ops-xllm-custom_linux-aarch64.run --install-path="$WORK/install" --quiet
v="$WORK/install/vendors/custom_xllm_math"
export ASCEND_CUSTOM_OPP_PATH="$v" LD_LIBRARY_PATH="$v/op_api/lib:${LD_LIBRARY_PATH:-}"
export CUST_OPS_API_INCLUDE="$v/op_api/include" CUST_OPS_API_LIB="$v/op_api/lib"
cd fused_gdn_conv_qkv_gate
export ACLNN_RUNNER="$WORK/runner"
runner="$PWD/tests/run_aclnn_fused_gdn_conv_qkv_gate.sh"
bash "$runner" --build
```

See [the C++ example](tests/aclnn_fused_gdn_conv_qkv_gate_runner.cpp) for the
two ACLNN calls. Query the workspace size and executor, execute on the supplied
stream and synchronize before reading the outputs.

## Validation

Use the [community task package](https://www.hiascend.com/activities/task-center/details/ea8f15ace7f04cbb8d3087d5eddac012)
to generate the 66 cases with `generate_data.py --suite all --shape-seed 42 --master-seed 7`.
Set INPUTS to the generated directory and GOLDEN to a directory containing
`<case_name>/<output_name>.npy` arrays from `golden.calc_reference_float64`
on the same input bytes. Keep all six reference arrays in FP64.
Use absolute input paths in the generated case descriptors. The suite needs
NumPy and the profiling wrapper needs msprof.

```bash
python3 tests/suite.py --mode both --runner "$runner" --device 0 \
  --cases-json "$INPUTS/case.generated.json" --golden-dir "$GOLDEN" \
  --work-dir "$WORK/results" --warmup 20 --iterations 100
```

The shell wrapper collects device task durations. The 16 fixed cases use
the published Atlas 800T A3 baselines in `tests/suite.py`. Group scores
are arithmetic means of individual speedups. The 66 accuracy cases check
all six outputs, including the entire cache and exact BF16 cache equality.

## Regression for a failed performance case

With the same environment and compiled runner, run the following check on
an idle device. Use a new output directory.

```bash
python3 tests/verify_runner_failure.py --device 0 \
  --cases-json "$INPUTS/case.generated.json" --golden-dir "$GOLDEN" \
  --work-dir "$WORK/runner-failure"
```

The check redirects only the `dec_b4_d4096` QKV path in a separate manifest
to a missing file. It runs the ACLNN profiling wrapper for all 16 cases.
It requires the expected input error, 100 samples for each of the 15 other
cases, a nonzero suite exit and `full_acceptance=false`. The original input
files and the successful benchmark run remain untouched.

## Gate precision and cache bounds

Use the compiled C++ runner directly for the host checks. The signed attribute
overrides call only the ACLNN workspace query. They never launch a kernel.
The checks cover negative offsets, valid endpoints, insufficient capacity
and integer overflow in the channel dimensions.

```bash
python3 tests/verify_host_rejection.py --runner "$ACLNN_RUNNER" \
  --work-dir "$WORK/host-checks" --device 0
python3 tests/gen-softplus-cases.py --out-dir "$WORK/softplus"
python3 tests/suite.py --mode precision --runner "$ACLNN_RUNNER" --device 0 \
  --cases-json "$WORK/softplus/cases_softplus.json" \
  --golden-dir "$WORK/softplus/golden" --work-dir "$WORK/gate-checks"
```

The generator uses PyTorch, NumPy and ml_dtypes. The zero-bias grid includes
`a=-20, a_log=20` and `a=-40, a_log=40`. Separate cases vary the bias across
heads. The suite checks overflow against the FP64 reference rounded to the
output dtype. It reports matching infinities separately from finite errors.
