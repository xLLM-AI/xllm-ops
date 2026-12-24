# Copyright 2026 The xLLM Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://github.com/xLLM-AI/xllm-ops/blob/main/LICENSE
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Deterministic packed-page fixtures, scalar oracle and PyTorch baseline."""

import json
import random
from collections.abc import Callable, Sequence
from importlib.util import module_from_spec, spec_from_file_location
from itertools import accumulate
from pathlib import Path

import torch

# Match a standalone runner and avoid importing another operator's solution.py.
_path = Path(__file__).resolve().parents[1] / "solution.py"
_spec = spec_from_file_location("packed_page_indices_solution", _path)
if _spec is None or _spec.loader is None:
    raise ImportError(f"Cannot load {_path}")
solution = module_from_spec(_spec)
_spec.loader.exec_module(solution)

CASES = json.loads(Path(__file__).with_name("cases.json").read_text(encoding="utf-8"))
TARGET_US = {"packed_perf_small": 40, "packed_perf_large": 75}
TIMED = (*TARGET_US, "packed_route_32736", "packed_route_32768")


def make_inputs(name: str) -> list[torch.Tensor]:
    case = CASES[name]
    if "values" in case:
        return [torch.tensor(value, dtype=torch.int32) for value in case["values"]]

    rng = random.Random(case.get("seed", 20261030))
    layers, blocks = case.get("layers", 2), case.get("blocks", 31)
    rows, columns = case["requests"], case["columns"]
    perm = list(range(layers * blocks))
    rng.shuffle(perm)
    mapping = torch.tensor(perm, dtype=torch.int32).reshape(layers, blocks)
    if case.get("single"):
        mapping = mapping[0]
    data = [rng.randrange(blocks) for _ in range(rows * columns)]
    if data:
        data[0], data[-1] = -1, -9
    x = torch.tensor(data, dtype=torch.int32).reshape(rows, columns)
    counts = [rng.randrange(columns + 1) for _ in range(rows)]
    if rows > 1:
        counts[1] = 0
    cu = torch.tensor(list(accumulate(counts, initial=0)), dtype=torch.int32)
    return [x, mapping, cu]


def oracle(inputs: Sequence[torch.Tensor]) -> torch.Tensor:
    """Translate each row's prefix in request order, independently of either implementation."""
    x, mapping, cu = inputs
    rows, offsets = x.tolist(), cu.tolist()
    pages = [p for i, row in enumerate(rows) for p in row[: offsets[i + 1] - offsets[i]]]
    tables = mapping.reshape(-1, mapping.size(-1)).tolist()
    result = [[-1 if p < 0 else table[p] for p in pages] for table in tables]
    out = torch.tensor(result, dtype=torch.int32)
    return out[0] if mapping.ndim == 1 else out


def baseline(inputs: Sequence[torch.Tensor]) -> Callable[[], torch.Tensor]:
    """The timed baseline fixes cu during preparation and gathers X anew per call."""
    x, mapping, cu = inputs
    offsets = cu.cpu().tolist()
    positions = [r * x.size(1) + j for r in range(x.size(0)) for j in range(offsets[r + 1] - offsets[r])]
    ids = torch.tensor(positions, dtype=torch.int64, device=x.device)

    def call() -> torch.Tensor:
        table = mapping.reshape(-1, mapping.size(-1))
        flat = x.reshape(-1).index_select(0, ids).to(torch.int64)
        pages = table.index_select(1, flat.clamp_min(0))
        out = torch.where(flat.reshape(1, -1) < 0, -1, pages).to(torch.int32)
        return out.reshape(*mapping.shape[:-1], flat.numel())

    return call
