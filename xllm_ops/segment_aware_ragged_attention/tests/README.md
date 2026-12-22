# SegmentAwareRaggedAttention tests

The [ACLNN example](../examples/test_aclnn_segment_aware_ragged_attention.cpp)
compares outputs against a CPU float64 reference. It checks segment visibility
with nonconstant values, paged KV with GQA and a heterogeneous batch, and large
positive and negative finite scales on Ascend 950. Both scale descriptor
shapes are covered. It also checks single-segment requests for rules 0/1/2.
Build and install the operator using the [operator README](../README.md),
then run the example from the repository root in the same environment.

| Tiling key | On-device cases |
| --- | --- |
| 2 | Contiguous small-head stream, batched paired small heads, and both large finite scales |
| 3 | D128 paged prefix epoch with four pages mapped in a noncontiguous order |
| 4 | D128 heterogeneous batch with mixed segment boundaries |
| 5 | D128 single request with six segments and no cached prefix |

```bash
op_dir=xllm_ops/segment_aware_ragged_attention
example="$SARA_INSTALL_ROOT/test_aclnn_segment_aware_ragged_attention"
g++ -O2 -std=c++17 "$op_dir/examples/test_aclnn_segment_aware_ragged_attention.cpp" \
    -I"$CANN_PATH/include" -I"$ASCEND_CUSTOM_OPP_PATH/op_api/include" \
    -L"$CANN_PATH/lib64" -L"$ASCEND_CUSTOM_OPP_PATH/op_api/lib" \
    -lcust_opapi -lascendcl -lnnopbase -o "$example"
"$example"
```

## Full accuracy suite

The [case catalog](pytest/cases.json) includes 16 fixed, 38 sampled, and 12
representative combination cases. The `request_fields` array labels the
geometry values for each request. Each pytest case generates BF16 inputs and
compares the ACLNN output with a CPU float64 reference.

Build and install the operator as described in the [operator README](../README.md).
With pytest, PyTorch and a matching `torch_npu` installed, run from the repository root.
Set `ASCEND_CUSTOM_OPP_PATH` to the installed vendor directory and select the
physical Ascend 950 device in `ASCEND_RT_VISIBLE_DEVICES`.

```bash
export CANN_PATH=/path/to/cann
source "$CANN_PATH/set_env.sh"
export ASCEND_CUSTOM_OPP_PATH=/path/to/local/install/vendors/sara950_xllm_math
export LD_LIBRARY_PATH="$ASCEND_CUSTOM_OPP_PATH/op_api/lib:${LD_LIBRARY_PATH:-}"
export ASCEND_RT_VISIBLE_DEVICES=0
python -m pytest -q xllm_ops/segment_aware_ragged_attention/tests/pytest \
    -o junit_family=xunit1 --junitxml=/tmp/segment_accuracy.xml
```

The suite compiles the ACLNN test helper with `g++` and checks overall
absolute error, rule 2 absolute error, and mixed tolerance. The JUnit report
includes per-case errors and Top-10 consistency. To run an individual case,
append `-k base_b1`.

If an unrelated installed pytest plugin fails during startup, retry the
command with `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`.
