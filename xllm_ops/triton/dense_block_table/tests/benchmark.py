# Copyright 2026 The xLLM Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

"""Report setup, first use and steady-state measurements as JSON lines."""

import json
from time import perf_counter_ns

import torch
import torch_npu

from xllm_ops.triton.dense_block_table.solution import prepare


def _measure(rows: int, columns: int, layers: int, blocks: int) -> None:
    x = torch.arange(rows * columns, dtype=torch.int32).view(rows, columns) % blocks
    x[:, ::13] = -1
    m = torch.arange(layers * blocks, dtype=torch.int32).view(layers, blocks)
    expected = m[:, x.long().clamp_min(0)].masked_fill(x < 0, -1)
    inputs = [x.to("npu"), m.to("npu")]
    torch.npu.synchronize()
    start = perf_counter_ns()
    plan = prepare(inputs, {})
    torch.npu.synchronize()
    prepared = perf_counter_ns()
    first = plan.run()
    torch.npu.synchronize()
    finished = perf_counter_ns()
    torch.testing.assert_close(first.cpu(), expected)
    del first

    for _ in range(50):
        plan.run()
    torch.npu.synchronize()
    rounds = []
    for _ in range(6):
        begin = perf_counter_ns()
        for _ in range(200):
            plan.run()
        torch.npu.synchronize()
        rounds.append((perf_counter_ns() - begin) / 200_000)

    before = torch.npu.memory_allocated()
    torch.npu.reset_peak_memory_stats()
    output = plan.run()
    torch.npu.synchronize()
    peak = torch.npu.max_memory_allocated() - before
    torch.testing.assert_close(output.cpu(), expected)
    print(
        json.dumps(
            {
                "shape_RCLB": [rows, columns, layers, blocks],
                "prepare_us": (prepared - start) / 1000,
                "first_run_us": (finished - prepared) / 1000,
                "warm_run_us": rounds,
                "peak_increment_bytes": peak,
                "torch_npu": torch_npu.__version__,
            }
        )
    )


if __name__ == "__main__":
    for block_count in (3000, 3001, 4097):
        for width in (1000, 1001, 1002):
            _measure(1, width, 2, block_count)
    _measure(8, 64, 8, 1024)
    _measure(64, 256, 32, 4096)
