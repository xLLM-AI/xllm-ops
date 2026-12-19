# Packed page indices for Triton Ascend

Pack the active prefixes of a ragged batch of logical page tables into physical
page indices. The operator translates metadata only. The KV cache stays in place.

Run the commands below from the directory containing `solution.py`. In xllm-ops
this is `xllm_ops/triton/packed_page_indices/`.

## Requirements and build

The target is an Ascend 910C with CANN 9.1.0. The reference software stack uses
Python 3.12, PyTorch 2.10.0, torch-npu 2.10.0.post4 and triton-ascend 3.2.2.
Activate the matching CANN and PyTorch environment first. Install a C++17
compiler, Ninja and pytest. The tests use the current logical NPU.

```bash
python -c "import torch, torch_npu, triton; print(torch.npu.get_device_name(torch.npu.current_device()))"
ninja --version
```

The first `prepare` for a large output builds [finish.cpp](finish.cpp) through
`torch.utils.cpp_extension.load`. PyTorch caches the extension. Set
`TORCH_EXTENSIONS_DIR` to a writable directory before running if you want a
separate build cache. Triton compiles on the first nonempty call for a kernel
specialization. This Python entry point runs independently of the Ascend C
package build.

## Example

```python
import torch
import torch_npu
from solution import prepare, run

x = torch.tensor([[0, 2, -1], [3, 1, -1], [1, -1, -1]], device="npu", dtype=torch.int32)
mapping = torch.tensor([[3, 0, 6, 1], [5, 2, 7, 4]], device="npu", dtype=torch.int32)
cu = torch.tensor([0, 2, 2, 3], device="npu", dtype=torch.int32)
inputs = [x, mapping, cu]
plan = prepare(inputs, {})
first = plan.run()
assert first.cpu().tolist() == [[3, 6, 0], [5, 7, 2]]

# Move one page to the second request while preserving the total.
cu[1] = 1
assert plan.run().cpu().tolist() == [[3, 1, 0], [5, 4, 2]]
assert first.cpu().tolist() == [[3, 6, 0], [5, 7, 2]]
assert torch.equal(plan.run(), run(inputs, {}))
```

Pass contiguous ND int32 tensors on one NPU. The cumulative counts start at
zero. Each increment selects a prefix of the corresponding row of `x`.
Negative page IDs inside a prefix produce `-1`. A mapping of shape `[B]`
returns `[P]`, while `[L,B]` returns `[L,P]`, including when `L = 1`.
See [DESIGN.md](DESIGN.md) for the input contract, storage lifetime and costs.

## Verification

Run the fixture, validation and timing-statistics checks with CPU PyTorch and
pytest. These checks use an independent scalar oracle and frozen expected values.

```bash
python -m pytest -q tests/test_packed_reference.py
```

On the target NPU, run the full suite and collect the latency and memory report.

```bash
python -m pytest -q -rs tests
python tests/benchmark_packed.py > packed-page-results.json
```

Check the pytest summary for skipped device tests. The NPU suite exercises
14 fixtures, eight invalid calls and recovery, same-total count changes,
storage rebinding at offset one, two streams and retained outputs. The
benchmark checks both implementations against the oracle before timing.
A missed primary latency target, an inconclusive gain or a failure to release
active allocations returns a nonzero exit status.
