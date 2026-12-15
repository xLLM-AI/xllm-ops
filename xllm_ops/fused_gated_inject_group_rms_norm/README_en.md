# FusedGatedInjectGroupRmsNorm (Ascend Atlas 800T A3)

Ascend C + ACLNN fused operator for multi-stream Hyper-Connections (mHC) gated residual injection and per-stream grouped RMSNorm under a strict zero extra HBM workspace (`workspaceSize == 0`) constraint:

```text
combined[t, h, g]     = fp32(residual[t, h, g]) + fp32(gate[t, h]) * fp32(output[t, g])
residual_out[t, h, g] = cast<T>(combined[t, h, g])
inv_rms[t, h]         = rsqrt(mean_g(combined[t, h, g]^2) + epsilon)
gamma[h, g]           = add_gamma_offset ? (fp32(weight[h, g]) + 1.0) : fp32(weight[h, g])
normed[t, h, g]       = cast<T>((combined[t, h, g] * inv_rms[t, h]) * gamma[h, g])
```

## Key Features

- **Target Hardware**: Ascend Atlas 800T A3 (`Ascend910_93`, `DAV_2201`), compatible with `Ascend910B`.
- **Data Types**: `BFLOAT16`, `FLOAT16`, `FLOAT32` (matching input/output dtype; internal reduction and affine math in FP32).
- **Dynamic Shape & Full-Range Coverage**: Arbitrary `rank >= 2`, non-power-of-2 hidden sizes (`2560/3072/3584/5120`), unaligned tails (`195`), ultra-wide dimensions (`8192+`), empty tensors (`num_tokens == 0`), and `AutoContiguous` non-contiguous views.
- **Strict Zero HBM Workspace**: `GetWorkspaceSize` returns `0` across all contiguous ND paths.
- **Four-Mode Adaptive Kernel Routing**:
  - Mode 0 (`10/20/30`): FP32 pre-offset `gamma` resident in UB + per-token `output[t]` reuse + batched `gate` prefetch + binary `Add`/`BlockReduceSum` reduction + vector `Brcb` broadcast + 3-stage double-buffer overlap.
  - Mode 1 (`11/31`): Raw 16-bit `weight` resident in UB (`dim5120_t512_h4`).
  - Mode 2 (`12/22/32`): Streaming weight with `(token, stream)` row-split for low-batch Decode/MTP and wide 16-bit `G = 8192`.
  - Mode 3 (`13/23/33`): Zero-workspace two-pass Split-G fallback for ultra-wide FP32 `G = 8192` and `G > 8192`.

## Build & Install

```bash
source /usr/local/Ascend/cann/set_env.sh
bash build.sh -c ascend910_93 -n fused_gated_inject_group_rms_norm --no-build-transformer --no-build-flash
bash build/cann-ops-xllm-custom_linux-aarch64.run --quiet
export LD_LIBRARY_PATH=${ASCEND_HOME_PATH}/opp/vendors/custom_xllm_math/op_api/lib:${LD_LIBRARY_PATH}
```

## C++ ACLNN Example

```bash
OPP=${ASCEND_HOME_PATH}/opp/vendors/custom_xllm_math
A=${ASCEND_HOME_PATH}/aarch64-linux
g++ -O2 -std=c++17 xllm_ops/fused_gated_inject_group_rms_norm/examples/test_aclnn_fused_gated_inject_group_rms_norm.cpp \
  -o test_aclnn_fgi -I${OPP}/op_api/include -I${A}/include \
  -L${A}/lib64 -L${OPP}/op_api/lib -Wl,-rpath,${OPP}/op_api/lib -Wl,-rpath,${A}/lib64 \
  -lcust_opapi -lopapi -lnnopbase -lascendcl -lpthread
ASCEND_RT_VISIBLE_DEVICES=0 ./test_aclnn_fgi
```

## Documentation

- Design document: `docs/design.md`
- Chinese README: `README.md`
