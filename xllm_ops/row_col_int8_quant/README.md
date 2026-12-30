<!-- Copyright 2026 The xLLM Authors. Licensed under the Apache License, Version 2.0. -->

# Row and column INT8 quantization

`RowColInt8Quant` computes two independent INT8 quantizations of one FP16 matrix on Ascend 910C. The package provides the Ascend C kernel and the generated two-stage ACLNN API. See the [design notes](DESIGN.md) for rounding, tiling and workspace requirements.

## ACLNN interface

The input is a finite FP16 matrix in contiguous ND storage with shape `[M, N]`, where `1 ≤ M ≤ 4096` and `2 ≤ N ≤ 4096` with even `N`. The operator has no attributes.

| Result in return order | Shape | Type | Meaning |
| --- | --- | --- | --- |
| `q_row` | `[M, N]` | INT8 | Quantized using row maxima |
| `q_col` | `[M, N]` | INT8 | Quantized using column maxima, in input order |
| `row_max` | `[M]` | FP32 | Absolute maximum of each row |
| `col_max` | `[N]` | FP32 | Absolute maximum of each column |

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

## Test the installed ACLNN API

The [C++ test](../../test/cpp_test/row_col_int8_quant_test.cpp) calls the generated API on device 0. It checks the two quantizations and both maxima with an input whose row and column scales differ. It links to GTest, the vendor library and CANN. It has no PyTorch dependency.

Continue from `xllm_ops/` in the same shell. Use the repository's C++ test prerequisites, including GTest under `VCPKG_ROOT`. CMake looks for `aclnn_row_col_int8_quant.h` in `op_api/include/aclnnop/` and also accepts a flat `op_api/include/` layout. It registers the test only when the header is present. For a custom installation, point CMake at the installed `op_api` directory.

```bash
cd ../test/cpp_test
ASCEND_CUSTOM_PATH="$ASCEND_HOME_PATH" cmake -S . -B build_out -DCMAKE_BUILD_TYPE=Release \
  -DROW_COL_INT8_QUANT_OP_API_PATH="$vendor/op_api"
cmake --build build_out --target row_col_int8_quant_test
(cd build_out && ctest --output-on-failure -R '^row_col_int8_quant_test$')
```

## Python tests

Use Python 3.10 or later with NumPy and pytest. Run these commands from the repository root. The [reference suite](../../test/python_test/row_col_int8_quant/test_reference.py) runs on CPU. The `row_col_int8_quant_reference` build target runs the same suite when `ENABLE_TEST=ON`.

```bash
python3 -m pytest -q test/python_test/row_col_int8_quant/test_reference.py
```

Run the [device checks](../../test/python_test/row_col_int8_quant/npu_checks.py) in a separate process on an idle Ascend 910C with device 0 visible. Source the CANN environment and put the installed vendor directory first in `ASCEND_CUSTOM_OPP_PATH` as shown above. The tests call the installed ACLNN API and compare all four outputs with NumPy on 27 public cases and 12 nonzero-offset inputs.

```bash
python3 -m pytest -q -rs test/python_test/row_col_int8_quant/npu_checks.py
```
