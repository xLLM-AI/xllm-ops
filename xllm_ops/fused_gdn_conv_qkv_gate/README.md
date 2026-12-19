# FusedGdnConvQkvGate

Ascend C ACLNN fused operator for Gated DeltaNet linear-attention front end on **Ascend Atlas 800T A3 (Ascend910_93)**.

## Functional Summary

- Inputs: `qkv [T, C]`, `conv_weight [K, C]`, `conv_cache [S, H, W]` (in-place alias with `conv_cache_out`), `cu_seqlens [N+1]` int32, `conv_read_indices [N]` int32, `conv_write_indices [N]` int32, `initial_state [N]` bool, `a [T, HV]`, `b [T, HV]`, `a_log [HV]` fp32, `dt_bias [HV]` fp32.
- Attributes: `key_dim` (required), `value_dim` (required), `compute_gate` (optional, default `true`), `cache_col_offset` (optional, default `0`).
- Outputs: `q_out [T, key_dim]`, `k_out [T, key_dim]`, `v_out [T, value_dim]`, `g_out [T, HV]`, `beta_out [T, HV]`, `conv_cache_out [S, H, W]` (same storage as `conv_cache`).
- Semantics match `golden.py`: causal depthwise conv (K taps, FP32 accumulation) + SiLU, split to Q/K/V; in-place cache update for `write_idx >= 0` (`cache_out[wi, 0:hist] = full[-hist:]`, extra rows `[hist, H)` zeroed); optional gate `g = -exp(a_log) * softplus(a + dt_bias)`, `beta = sigmoid(b)`.
- dtypes: BF16 / FP16 / FP32 (all 6 outputs share qkv dtype); `a_log`/`dt_bias` are FP32; indices INT32; `initial_state` BOOL.

## Build & Install (xllm-ops root build system)

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export PATH=/usr/local/python3.12.16/bin:$PATH   # python with torch / torch_npu
cd xllm-ops
bash build.sh -n fused_gdn_conv_qkv_gate -c ascend910_93 \
    --build-dir=<build_dir> --no-build-transformer --no-build-flash
```

The build installs the custom vendor package into
`$ASCEND_HOME_PATH/opp/vendors/custom_xllm_math/` and writes `opp/vendors/config.ini`.
If the kernel source is modified incrementally in a reused build directory, delete
`<build_dir>/binary/ascend910_93/gen/*.done` and `<build_dir>/binary/ascend910_93/bin/fused_gdn_conv_qkv_gate/*.o`
to force kernel recompilation.

## Run / Test

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export LD_LIBRARY_PATH=$ASCEND_HOME_PATH/opp/vendors/custom_xllm_math/op_api/lib:$LD_LIBRARY_PATH
export ASCEND_RT_VISIBLE_DEVICES=0

# standalone ACLNN runner (accuracy / perf / memory)
g++ -std=c++17 -O2 tests/gdn_runner.cpp \
    -I$ASCEND_HOME_PATH/include \
    -I$ASCEND_HOME_PATH/opp/vendors/custom_xllm_math/op_api/include \
    -I$ASCEND_HOME_PATH/opp/vendors/custom_xllm_math/op_api/include/aclnnop \
    -L$ASCEND_HOME_PATH/aarch64-linux/lib64 \
    -L$ASCEND_HOME_PATH/opp/vendors/custom_xllm_math/op_api/lib \
    -lascendcl -lacl_op_compiler -lnnopbase -lcust_opapi -o tests/gdn_runner

# generate the 66 accuracy cases (and manifest) into tests/generated_data/v1
python tests/generate_data.py --suite all

# accuracy self-check against golden.py (float64 reference) + extra unit tests
python tests/run_all.py --all --manifest tests/generated_data/v1/manifest.json
python tests/extra_tests.py

# python ctypes wrapper + perf profiler (torch_npu.profiler)
python tests/perf_bench.py --cases dec_b1_d4096 --warmup 20 --iters 100
```

`tests/` includes `golden.py`, `generate_data.py`, `case.json`, `case_list.json` and `op.json`
from the taskbook, so the cases and reference outputs are reproducible from a clean checkout.
Alternatively set `GDN_TASKBOOK` to an external taskbook directory containing `golden.py` and a
`generated_data/v1` or `inputs/v1` manifest (the personal repository also archives the full
`inputs/` and `golden/` via Git LFS). `gdn_runner` and `GDN_RUNNER` override its path.

`tests/gdn_runner.cpp` reads a simple text descriptor (see `tests/gdn_op.py` / self-test scripts)
and invokes `aclnnFusedGdnConvQkvGateGetWorkspaceSize` / `aclnnFusedGdnConvQkvGate`.
`example/example_call.py` shows the minimal Python ctypes call path.

## Design Highlights

- Column-independent convolution: columns are split across AIV cores in 32B-aligned blocks
  (zero cross-core reduction), with balanced per-core column widths.
- Decode/MTP low-latency: small-token launches (`T <= 64`) use a reduced core count
  (`min(aivCoreNum, 16)` cores) to cut per-launch core startup overhead; single-tile
  sequences write cache directly from the UB tile rows (no extra GM reload).
- Prefill / varlen: per-sequence token tiling with UB double-buffer-free event pipelining,
  weights loaded once per stripe into UB, `Mul`/`MulAddDst` with repeat-stride row batching
  (64-column vector chunks, multiple chunks per stripe).
- In-place safety: cache writes touch only `write_idx` slot, `[cache_col_offset, cache_col_offset+conv_dim)`
  columns and rows `[0, hist)` (plus `[hist, H)` zeroing); prefix is loaded before write-back.
  Input contract (taskbook §2.1): valid write slots are pairwise distinct and must not overlap any
  other sequence's read slot; only same-sequence `read == write` is allowed, so sequential in-place
  updates never clobber a prefix still needed by a later sequence.
- Gate: padded row layout (`HG = align_up(HV, 16)`) with vectorized tiled `dt_bias` / `-exp(a_log)`
  buffers (no scalar UB loops); numerically stable `softplus = max(x,0) + log(1+exp(-|x|))`;
  `sigmoid` via `Div` for FP32 accuracy.
- Workspace: `0` bytes (`GetWorkspaceSize` returns 0); no HBM intermediate buffers.

See `docs/design.md` (in this operator directory) for full design and verification details.
