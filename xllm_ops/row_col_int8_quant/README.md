<!-- Copyright 2026 The xLLM Authors. Licensed under the Apache License, Version 2.0. -->

# Row and column INT8 quantization

`RowColInt8Quant` computes two independent INT8 quantizations of one FP16 matrix on Ascend 910C. The xllm-ops build registers the Ascend C kernel and generates the two-stage ACLNN API. The optional PyTorch extension exercises that package and a direct launch of the same device code. Its [design](DESIGN.md) covers rounding, tiling, workspace and stream ownership.

## Interface

Pass a list or tuple containing one finite FP16 NPU tensor with contiguous ND storage. The matrix has shape `[M, N]` with `1 ≤ M ≤ 4096` and even `2 ≤ N ≤ 4096`. Attributes must be empty or omitted. Strided slices and packed storage such as FRACTAL_NZ are rejected. A contiguous ND slice may have a nonzero storage offset.

| Result in return order | Shape | Type | Meaning |
| --- | --- | --- | --- |
| `q_row` | `[M, N]` | INT8 | Quantized using row maxima |
| `q_col` | `[M, N]` | INT8 | Quantized using column maxima, in input order |
| `row_max` | `[M]` | FP32 | Absolute maximum of each row |
| `col_max` | `[N]` | FP32 | Absolute maximum of each column |

```python
import torch
import torch_npu

import solution

x = torch.randn((65, 258), dtype=torch.float16, device="npu")
q_row, q_col, row_max, col_max = solution.run([x], {})
direct = solution.run_direct([x], {})
prepared = solution.prepare([x], {})
outputs = prepared.run()
```

`run` uses the generated two-stage ACLNN API. Each invocation returns four fresh, independently allocated tensors. `run_direct` launches the same three stages separately for cross-checking. `prepare` retains the input, outputs and workspace for repeated direct launches. `prepared.run()` and `prepared()` reuse those outputs. Copy any result you need to retain before calling the plan again. Use one plan per stream. The plan reads the current storage of the original tensor on every call. Rebinding it with `set_()` is valid if the shape, device, dtype and contiguous ND layout stay compatible. Create a new plan when changing shape.

## Build the ACLNN package

Start at the repository root on an Ascend 910C host. The commands target Ascend910_9382 with CANN 9.1.0. Adjust the CANN location for your installation.

```bash
source /usr/local/Ascend/cann-9.1.0/set_env.sh
cd xllm_ops
bash build.sh --pkg --soc=ascend910_93 --vendor_name=custom --ops=row_col_int8_quant -j16
install_dir="$PWD/build/row-col-opp"
mkdir -p "$install_dir"
bash ./build/cann-ops-xllm-custom*.run --install-path="$install_dir"
vendor="$install_dir/vendors/custom_xllm_math"
export ASCEND_CUSTOM_OPP_PATH="$vendor${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
```

The generated header exposes `aclnnRowColInt8QuantGetWorkspaceSize` and `aclnnRowColInt8Quant`. The operator uses the default build list for `ascend910_93`. Its [host code](op_host/) defines the input and output formats, infers shapes and types, and computes the launch configuration. The [device entry](op_kernel/row_col_int8_quant.cpp) runs all three stages.

## Build the optional PyTorch extension

The Python entry points are provided for validation from a source checkout. Installing the ACLNN package does not install `solution.py` or the PyTorch extension into `site-packages`. By default, `solution.py` loads `build_out/librow_col_torch.so` relative to its own directory.

For the Python example and NPU checks, use PyTorch 2.10.0, torch_npu 2.10.0.post4, Python 3.12, NumPy 2.2.6 and pytest. The extension also requires CMake 3.19 or later, a C++17 compiler and glog with its CMake package. Add the glog prefix to `CMAKE_PREFIX_PATH` if needed.

Continue in the same shell from `xllm_ops/` with one visible NPU. The vendor directory containing the generated header and library must come first in `ASCEND_CUSTOM_OPP_PATH`.

```bash
cd row_col_int8_quant
cmake -S bindings -B build_out -DCMAKE_BUILD_TYPE=Release \
  -DACLNN_ROOT="$vendor" \
  -DTORCH_ROOT="$(python3 -c 'import torch; print(torch.__path__[0])')" \
  -DTORCH_NPU_ROOT="$(python3 -c 'import torch_npu; print(torch_npu.__path__[0])')"
cmake --build build_out --parallel 2
./build_out/run_aclnn_example 0
python3 -m pytest -q -rs -s tests/test_reference.py tests/npu_checks.py
```

For an out-of-tree build, set `XLLM_ROW_COL_INT8_QUANT_EXTENSION` to the full path of the library before the first call. For example, after configuring with `-B "$HOME/build/row-col"`, build and select that copy.

```bash
cmake --build "$HOME/build/row-col" --parallel 2
export XLLM_ROW_COL_INT8_QUANT_EXTENSION="$HOME/build/row-col/librow_col_torch.so"
```

Keep the companion `lib/librow_col_kernels.so` in the build directory. An invalid override raises an error showing the selected path. The first successful load is cached for the process. `ASCEND_CUSTOM_OPP_PATH` still selects the ACLNN vendor for `run`.

## Tests

- `python3 -m pytest -q tests/test_reference.py` needs only CPU PyTorch, NumPy and pytest. It checks extension path selection, the frozen case definitions, reference arithmetic, tolerance and Python argument errors. With `ENABLE_TEST=ON`, the `row_col_int8_quant_reference` CMake target runs the same suite.
- `tests/npu_checks.py` requires the built extension and an NPU. It checks 27 public inputs, 12 nonzero-offset inputs, recovery after each invalid call, packed storage, input rebinding, output independence, stream lifetimes, memory and timing. Use `-k fractal_nz -rs` to see whether the device produced a contiguous FRACTAL_NZ input. The test reports a skip if the cast returns a different format or a strided tensor.
- The five performance cases measure fresh-output ACLNN calls after 50 warmups, with five rounds of 200 calls. The test prints each round in microseconds per call and compares the median with the fastest numerically valid baseline on the same device. Run timing tests on an otherwise idle device.
