<!-- Copyright 2026 The xLLM Authors. Licensed under the Apache License, Version 2.0. -->

# RowColInt8Quant design

## Arithmetic

For a finite FP16 matrix `x`, let `r[i]` be the largest absolute value in row `i` and `c[j]` the largest in column `j`. The two statistics are returned as FP32 absolute maxima. For a nonzero maximum `s`, quantize each element with

```text
ratio = fp32(127 / s)
q = int8(round_to_nearest_even(clamp(fp32(x * ratio), -127, 127)))
```

A zero maximum gives a zero result along that axis. The row path selects a zero multiplier. The column path clamps the divisor to at least `1e-20`, below the smallest positive FP16 value. The product is rounded in FP32 to an INT32 integer before conversion through FP16 to INT8. Every integer in this range is exactly representable in FP16. Rounding the product to FP16 first could change a half-integer decision.

## Device work

The [Ascend C kernel](op_kernel/row_col_int8_quant.h) runs in three stages. Write `R = ceil(M / 64)` and `C = ceil(N / 256)`. Shape inference preserves each unknown dimension (`-1`) in both quantized matrices and its corresponding maximum vector. Tiling checks the concrete bounds and writes `M` and `N` to the launch data at runtime. Tiling assigns `min(R*C, available AIV cores, 48)` blocks. Each block takes jobs in strides of the block count.

1. A 64 × 256 tile at `(a, b)` writes 64 row maxima and 256 column maxima to separate scratch arrays at offsets `(a*C + b)*64` and `(a*C + b)*256`. Short tiles are zero-filled. Row reductions use groups of 64 columns. Column reductions halve the row count at each step.
2. The first `R` merge jobs reduce row maxima across column tiles. The other `C` jobs reduce column maxima across row tiles. Only valid elements are written to the FP32 outputs.
3. A 32 × 256 tile reads the input at `row*N + col`. It reuses the same FP16 tile for both quantizations, broadcasts the column multipliers across rows and writes both INT8 matrices in row-major order. No full-matrix transpose or FP32 workspace is needed.

The [device entry](op_kernel/row_col_int8_quant.cpp) uses two `SyncAll` barriers between stages. Each stage has its own on-chip buffers. The statistics stage uses FP16 and FP32 tiles plus vector reduction buffers. The merge stage uses two 256-element FP32 vectors. The final stage keeps both INT8 outputs, the input, scales and conversion scratch on chip.

## Workspace budget

Partial maxima occupy `4*R*C*(64+256)` bytes. The [tiling code](op_host/row_col_int8_quant_tiling.cpp) adds the platform's `GetLibApiWorkSpaceSize()` for synchronization. Native ACLNN callers allocate the total returned by `aclnnRowColInt8QuantGetWorkspaceSize`.

The **16 MiB** synchronization allowance in [the original task, section 3.4](https://github.com/xLLM-AI/xllm/blob/51291be3cd2e154b8a594a97b81e0306164d57f1/xllm/core/kernels/npu/xllm_ops/row_col_int8_quant/docs/%E4%BB%BB%E5%8A%A1%E4%B9%A6.md#L64-L66) matches the measurements for [Ascend910_9382 with CANN 9.1.0](https://github.com/xLLM-AI/xllm/blob/51291be3cd2e154b8a594a97b81e0306164d57f1/xllm/core/kernels/npu/xllm_ops/row_col_int8_quant/task_submission/environment.json).

In all five [original device measurements](https://github.com/xLLM-AI/xllm/blob/51291be3cd2e154b8a594a97b81e0306164d57f1/xllm/core/kernels/npu/xllm_ops/row_col_int8_quant/task_submission/engineering.json#L17-L101), `native_workspace_bytes - direct_workspace_bytes` was 16,777,216 bytes. For the 4096 × 4096 input, ACLNN requested 18,087,936 bytes and the partial maxima occupied 1,310,720 bytes. This is a measurement for that platform. The kernel uses the platform query at tiling time and has no hard-coded synchronization allowance.

## Validation

The [C++ test](../../test/cpp_test/row_col_int8_quant_test.cpp) calls the two-stage ACLNN API on a 2 × 2 matrix. Its last element rounds to 32 by row and 64 by column, so interchanging the outputs fails the test.

The [device tests](../../test/python_test/row_col_int8_quant/npu_checks.py) compare 27 public cases and 12 additional inputs against the [NumPy reference](../../test/python_test/row_col_int8_quant/task/golden.py). The additional inputs start one FP16 element into their allocations. The tests check that the input bits are unchanged and both maxima match bit for bit. INT8 values must match exactly on zero and tie cases. Other cases permit a difference of one only within `2e-5` of a half-integer before rounding.
