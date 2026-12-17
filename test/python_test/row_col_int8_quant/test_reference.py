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

"""CPU checks for the public vectors and NumPy reference."""

import hashlib
import json

import numpy as np
import pytest

from .task import golden


def test_case_definitions() -> None:
    digests = {}
    for case in golden.CASES:
        data = json.dumps(case, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        digests[case["case_name"]] = hashlib.sha256(data.encode()).hexdigest()
    assert len(golden.CASES) == len(digests) == 27
    assert digests == golden.COVERAGE["public_cases"]
    assert [c["case_name"] for c in golden.PERFORMANCE_CASES] == golden.COVERAGE["performance_case_ids"]


def test_independent_scales_and_zero_axes() -> None:
    x = np.array([[0, 0, 0], [0, 2, -4], [0, -8, 1]], dtype=np.float16)
    qr, qc, rows, cols = golden.calculate(x)
    np.testing.assert_array_equal(qr, [[0, 0, 0], [0, 64, -127], [0, -127, 16]])
    np.testing.assert_array_equal(qc, [[0, 0, 0], [0, 32, -127], [0, -127, 32]])
    np.testing.assert_array_equal(rows, [0, 4, 8])
    np.testing.assert_array_equal(cols, [0, 8, 4])


def test_round_to_even() -> None:
    x = np.array([[127, 0.5, 1.5, 2.5, -0.5, -1.5, -2.5, 0]], dtype=np.float16)
    qr, qc, _, _ = golden.calculate(x)
    np.testing.assert_array_equal(qr, [[127, 0, 2, 2, 0, -2, -2, 0]])
    np.testing.assert_array_equal(qc, [[127, 127, 127, 127, -127, -127, -127, 0]])


def test_rounding_tolerance_is_local() -> None:
    actual = np.array([1], dtype=np.int8)
    expected = np.array([0], dtype=np.int8)
    half = np.array([0.5], dtype=np.float32)
    assert golden.check_quantized(actual, expected, half, exact=False) == 1
    with pytest.raises(AssertionError):
        golden.check_quantized(actual, expected, half, exact=True)
    with pytest.raises(AssertionError):
        golden.check_quantized(actual, expected, half - 0.001, exact=False)
    with pytest.raises(AssertionError):
        golden.check_quantized(actual + 1, expected, half, exact=False)


@pytest.mark.parametrize("kind", ["zero_axes", "subnormal", "extreme", "ties_col"])
def test_transpose_exchanges_axes(kind: str) -> None:
    case = next(c for c in golden.CASES if c["kind"] == kind)
    x = golden.generate(case)
    qr, qc, rows, cols = golden.calculate(x)
    for actual, expected in zip(golden.calculate(x.T.copy()), (qc.T, qr.T, cols, rows), strict=True):
        np.testing.assert_array_equal(actual, expected)
