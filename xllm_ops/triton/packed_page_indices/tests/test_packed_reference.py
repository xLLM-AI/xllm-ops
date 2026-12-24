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

"""CPU checks for fixture integrity, validation and the independent baseline."""

import hashlib
import json

import pytest
import torch
from packed_cases import CASES, baseline, make_inputs, oracle, solution


@pytest.mark.parametrize("name", CASES)
def test_reference(name: str) -> None:
    inputs = make_inputs(name)
    expected = oracle(inputs)
    case = CASES[name]
    if "expected" in case:
        assert expected.tolist() == case["expected"]
    else:
        encoded = json.dumps(expected.tolist(), separators=(",", ":")).encode()
        assert hashlib.sha256(encoded).hexdigest() == case["expected_sha256"]
    assert solution._validate_values(*inputs) == expected.shape[-1]
    actual = baseline(inputs)()
    assert actual.is_contiguous() and actual.dtype == torch.int32
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("offsets", [[1, 2, 2, 3], [0, 2, 1, 3], [0, 4, 4, 4], [0], [0, 2**31 - 1, -(2**31), 0]])
def test_invalid_offsets(offsets: list[int]) -> None:
    x, mapping, _ = make_inputs("packed_literal")
    with pytest.raises(ValueError, match="cu"):
        solution._validate_values(x, mapping, torch.tensor(offsets, dtype=torch.int32))


def test_only_active_values_are_checked() -> None:
    x, mapping, cu = make_inputs("packed_literal")
    x[1].fill_(2**31 - 1)
    x[0, 0] = -(2**31)
    assert solution._validate_values(x, mapping, cu) == 3
    x[0, 0] = mapping.size(-1)
    with pytest.raises(ValueError, match="logical page"):
        solution._validate_values(x, mapping, cu)
    x[0, 0] = 0
    mapping[-1, -1] = -1
    with pytest.raises(ValueError, match="nonnegative"):
        solution._validate_values(x, mapping, cu)


def test_rank_and_size_checks() -> None:
    x, mapping, cu = make_inputs("packed_literal")
    for bad_table in (mapping[:0], mapping[:, :0], mapping[0, 0], mapping.unsqueeze(0)):
        with pytest.raises(ValueError, match="M must"):
            solution._validate_values(x, bad_table, cu)
    with pytest.raises(ValueError, match="X must"):
        solution._validate_values(x.flatten(), mapping, cu)
    with pytest.raises(ValueError, match="cu must"):
        solution._validate_values(x, mapping, cu.unsqueeze(0))
    # Each input fits int32. The output product alone exceeds the limit.
    x = torch.zeros((1, 65536), dtype=torch.int32)
    mapping = torch.zeros((32768, 1), dtype=torch.int32)
    with pytest.raises(ValueError, match="output exceeds"):
        solution._validate_values(x, mapping, torch.tensor([0, 65536], dtype=torch.int32))


def test_public_api_requires_npu() -> None:
    inputs = make_inputs("packed_literal")
    with pytest.raises(ValueError, match="NPU"):
        solution.prepare(inputs, {})
    with pytest.raises(ValueError, match="expected"):
        solution.prepare(inputs[:2], {})
    with pytest.raises(TypeError, match="dictionary"):
        solution.prepare(inputs, [])
    with pytest.raises(ValueError, match="attributes"):
        solution.prepare(inputs, {"unknown": 1})


def test_latency_gates() -> None:
    from benchmark_packed import summarize

    trial = summarize([45.0] * 6, [40.0] * 6, 40)
    assert trial["passed"] and trial["mean_saved_ci95_us"] == [5, 5]
    assert not summarize([45.0] * 6, [41.0] * 6, 40)["passed"]
    assert not summarize([40.0] * 6, [40.0] * 6, 40)["passed"]
    assert not summarize([32, 42, 43, 43, 43, 43], [40.0] * 6, 40)["passed"]
    assert summarize([18.0] * 6, [20.0] * 6, None)["passed"] is None
    with pytest.raises(ValueError):
        summarize([45.0] * 6, [40.0] * 5, 40)
