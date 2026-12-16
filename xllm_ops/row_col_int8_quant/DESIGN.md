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

Both launch modes share [the Ascend C routines](op_kernel/row_col_int8_quant.h). Write `R = ceil(M / 64)` and `C = ceil(N / 256)`. Shape inference preserves each unknown dimension (`-1`) in both quantized matrices and its corresponding maximum vector. Tiling checks the concrete bounds and writes `M` and `N` to the launch data at runtime. The ACLNN path assigns `min(R*C, available AIV cores, 48)` blocks. Each block takes jobs in strides of the block count.

1. A 64 × 256 tile at `(a, b)` writes 64 row maxima and 256 column maxima to separate scratch arrays at offsets `(a*C + b)*64` and `(a*C + b)*256`. Short tiles are zero-filled. Row reductions use groups of 64 columns. Column reductions halve the row count at each step.
2. The first `R` merge jobs reduce row maxima across column tiles. The other `C` jobs reduce column maxima across row tiles. Only valid elements are written to the FP32 outputs.
3. A 32 × 256 tile reads the input at `row*N + col`. It reuses the same FP16 tile for both quantizations, broadcasts the column multipliers across rows and writes both INT8 matrices in row-major order. No full-matrix transpose or FP32 workspace is needed.

The ACLNN kernel uses two `SyncAll` barriers between stages. The direct path submits three kernels to the current stream in order. Both keep the stages' on-chip buffers separate. The statistics stage uses FP16 and FP32 tiles plus vector reduction buffers. The merge stage uses two 256-element FP32 vectors. The final stage keeps both INT8 outputs, the input, scales and conversion scratch on chip.

## Storage and execution

The optional PyTorch extension’s native input check queries `at_npu::native::get_npu_format` before creating descriptors or preparing direct buffers. A logically contiguous tensor may still contain packed bytes. Each ACLNN descriptor uses the ND tensor's data pointer and a descriptor offset of zero, so a slice's storage offset is applied once. The prepared path keeps the device tensor, dimensions, launch counts, output buffers and scratch. It rechecks the live input and reads its current pointer on every launch. There is no CPU copy of the input matrix or Python list of its values.

The binding records input use on the current stream. Fresh ACLNN outputs and scratch are allocated on that stream and follow its FIFO order. A direct plan retains its own buffers and records their stream use. Queued commands capture metadata and addresses instead of retaining entire tensor objects. Python argument errors raise `TypeError` or `ValueError`. The C++ bindings throw `c10::ValueError` for incompatible tensors, including changes after preparation. Library loading errors propagate to the caller. Internal descriptor and launch failures use glog checks.

## Workspace budget

Partial maxima occupy `4*R*C*(64+256)` bytes. The [tiling code](op_host/row_col_int8_quant_tiling.cpp) adds the platform's `GetLibApiWorkSpaceSize()` for synchronization. Native ACLNN callers allocate the total returned by `aclnnRowColInt8QuantGetWorkspaceSize`.

The [optional PyTorch binding](bindings/aclnn_binding.cpp) reserves space on the caller thread because allocating device memory in the queue worker can make it wait on its own queue. It uses the **16 MiB** synchronization allowance from [the original task, section 3.4](https://github.com/xLLM-AI/xllm/blob/51291be3cd2e154b8a594a97b81e0306164d57f1/xllm/core/kernels/npu/xllm_ops/row_col_int8_quant/docs/%E4%BB%BB%E5%8A%A1%E4%B9%A6.md#L64-L66) for [Ascend910_9382 with CANN 9.1.0](https://github.com/xLLM-AI/xllm/blob/51291be3cd2e154b8a594a97b81e0306164d57f1/xllm/core/kernels/npu/xllm_ops/row_col_int8_quant/task_submission/environment.json). The worker checks the actual ACLNN query against the total capacity before launch and passes only the requested byte count to ACLNN.

In all five [original device measurements](https://github.com/xLLM-AI/xllm/blob/51291be3cd2e154b8a594a97b81e0306164d57f1/xllm/core/kernels/npu/xllm_ops/row_col_int8_quant/task_submission/engineering.json#L17-L101), `native_workspace_bytes - direct_workspace_bytes` was 16,777,216 bytes. For the 4096 × 4096 input, ACLNN requested 18,087,936 bytes and the partial maxima occupied 1,310,720 bytes. Recheck this allowance when changing the SoC or CANN version. Run `python3 -m pytest -q -s tests/npu_checks.py -k workspace_and_repeated_allocations` to see the queried size and synchronization allowance used per shape.

## Validation criteria

The NumPy reference checks both maxima bit for bit. INT8 values must match exactly on zero and tie cases. Other cases permit a difference of one only within `2e-5` of a half-integer before rounding. The device tests compare storage identities, input bits and result layouts, keep eight sets of outputs alive under allocation pressure and check recovery of live allocations after 20 calls.

The five timing cases use the original same-device comparison with FP32 reductions and two dynamic quantizations plus transpose. Only correct baselines count. The 4096 × 4096 case must match or beat the fastest one. The other four require at least 1.3× speedup. Peak live allocation is bounded by the output bytes, the workspace budget and 16 KiB of allocator rounding.
