<!-- Copyright 2026 The xLLM Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License. -->

# Dense block table translation on Ascend

Translate logical KV cache page IDs into physical page IDs before attention.
The operator reads address metadata only. It leaves the K/V data in place.

See [DESIGN.md](DESIGN.md) for the address calculation, dispatch threshold,
stream and memory ownership, and the performance protocol.

## Build and install

Target Ascend 910C with CANN 9.1.0, Python 3.12, PyTorch 2.10, a matching
torch_npu build and Triton Ascend 3.2.2. On a compatible build host, use
CMake 3.19 or later, Ninja, Python development headers and a C++ compiler
compatible with PyTorch. Run from the repository root in the target Python
environment.

```bash
op=xllm_ops/triton/dense_block_table
cmake -S "$op/bindings" -B build/dense_block_table -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DPython_EXECUTABLE="$(python -c 'import sys; print(sys.executable)')" \
  -DCMAKE_PREFIX_PATH="$(python -c 'import torch; print(torch.utils.cmake_prefix_path)')"
cmake --build build/dense_block_table
cmake --install build/dense_block_table --prefix "$PWD/build/dense_block_table/stage"
export PYTHONPATH="$PWD/build/dense_block_table/stage${PYTHONPATH:+:$PYTHONPATH}"
```

Deploy the staged Python package with its compiled extension. Match the
CPU architecture, Python ABI, PyTorch version and C++ ABI of the target.
The standalone CMake project leaves the Ascend C build unchanged. The large
path imports the installed extension during preparation. It does not invoke
a C++ compiler or write a PyTorch extension cache. The small path still
requires the Triton runtime and its kernel cache.

## Example

Source the CANN environment and ensure the installed package is on
`PYTHONPATH`.

```python
import torch
import torch_npu

from xllm_ops.triton.dense_block_table.solution import prepare, run

x = torch.tensor([[0, 2, -7]], device="npu", dtype=torch.int32)
m = torch.tensor([3, 0, 6, 1], device="npu", dtype=torch.int32)
plan = prepare([x, m], {})
assert plan.run().cpu().tolist() == [[3, 6, -1]]
m[2] = 5
assert plan.run().cpu().tolist() == [[3, 5, -1]]
assert run([x, m], {}).cpu().tolist() == [[3, 5, -1]]
```

## Contract and design

| Tensor | Shape | Values |
| --- | --- | --- |
| Logical table X | `[R, C]` | Negative for padding, otherwise less than B |
| Physical map M | `[B]` or `[L, B]` | Nonnegative physical page IDs |
| Result | `[R, C]` or `[L, R, C]` | −1 for padding, otherwise the selected page ID |

X and M must be contiguous ND int32 tensors on one NPU. Nonzero storage
offsets are supported. R and C may be zero. B and L must be positive.
Each tensor, including the result, must fit in 2³¹ − 1 elements.
A two-dimensional map retains its layer dimension even when L is one.

`prepare` accepts no operator attributes. It checks the storage format
separately from contiguity and reads back values once for range checks.
It keeps the input tensors and shape metadata, with no host value snapshots.
Callers can update values and rebind storage within the same contract.
Prepare again after changing shape. One-shot `run` includes preparation.

Each call uses the current stream on the input device and returns independent
contiguous storage. Callers must order work across streams and keep the input
storage alive until its consumers finish.

## Verification

```bash
python -m pytest -q -rs xllm_ops/triton/dense_block_table/tests
python -m xllm_ops.triton.dense_block_table.tests.benchmark
```

The CPU tests use the installed extension to check both mapping ranks and
output ownership. The device suite covers empty tables, extreme integers,
offsets, the dispatch boundary, varying lengths, input errors, stream use
and storage rebinding. It skips when no NPU is available. A format query
stub checks both rejection paths even on devices that cannot construct
contiguous int32 FRACTAL_NZ tensors. Inspect skip reasons for hardware coverage.

The benchmark emits JSON lines for each shape. It checks exact values
and reports synchronized preparation time, first call time, six means of
200 calls after 50 warmups, and peak active allocation above the warmed
baseline for one call including its output. For cold and warm comparisons,
use a fresh process with an empty `TRITON_CACHE_DIR`, then rerun with the same
directory. Shapes within each process
share caches. Use compiler traces to count actual compilations. Latency alone
cannot establish that count.
