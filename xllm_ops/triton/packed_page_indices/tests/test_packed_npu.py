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

"""Device checks for the public API on Triton Ascend."""

import pytest
import torch
from packed_cases import CASES, TARGET_US, baseline, make_inputs, oracle, solution

torch_npu = pytest.importorskip("torch_npu")
pytest.importorskip("triton")
pytestmark = pytest.mark.skipif(not torch.npu.is_available(), reason="requires a visible Ascend NPU")


def _offset_copy(tensor: torch.Tensor) -> torch.Tensor:
    storage = torch.empty(tensor.numel() + 1, dtype=tensor.dtype, device="npu")
    view = storage[1:].view(tensor.shape)
    view.copy_(tensor)
    assert view.storage_offset() == 1
    return view


def _check(actual: torch.Tensor, expected: torch.Tensor, inputs: list[torch.Tensor]) -> None:
    assert actual.device == inputs[0].device and actual.dtype == torch.int32
    assert actual.is_contiguous() and torch_npu.get_npu_format(actual) == torch_npu.Format.ND
    assert torch.equal(actual.cpu(), expected)
    if actual.numel():
        assert all(actual.untyped_storage().data_ptr() != t.untyped_storage().data_ptr() for t in inputs)


@pytest.mark.parametrize("name", CASES)
def test_packed_pages(name: str) -> None:
    cpu = make_inputs(name)
    expected = oracle(cpu)
    inputs = [_offset_copy(t) if CASES[name].get("offset") else t.to("npu") for t in cpu]
    prepared = solution.prepare(inputs, {})
    first = prepared.run()
    second = prepared.run()
    for output in (first, second, solution.run(inputs, {}), baseline(inputs)()):
        _check(output, expected, inputs)
    if first.numel():
        assert first.data_ptr() != second.data_ptr()
    for actual, original in zip(inputs, cpu, strict=True):
        assert torch.equal(actual.cpu(), original)


@pytest.mark.parametrize("name", TARGET_US)
def test_updates_and_rebinding(name: str) -> None:
    cpu = make_inputs(name)
    inputs = [t.to("npu") for t in cpu]
    prepared = solution.prepare(inputs, {})
    original = oracle(cpu)
    retained = prepared.run()
    _check(retained, original, inputs)

    # Move a page from row zero to the initially empty second row, keeping P.
    changed = [cpu[0].flip(1), torch.full_like(cpu[1], 2**31 - 1), cpu[2].clone()]
    changed[2][1] -= 1
    assert changed[2][1] >= 0 and changed[2][-1] == cpu[2][-1]
    current = cpu.copy()
    for i, value in enumerate(changed):
        current[i] = value
        inputs[i].copy_(value)
        _check(prepared.run(), oracle(current), inputs)

    for i, value in enumerate(cpu):
        current[i] = value
        inputs[i].set_(_offset_copy(value))
        expected = oracle(current)
        _check(prepared.run(), expected, inputs)
        _check(prepared.run(), expected, inputs)
    _check(retained, original, inputs)


@pytest.mark.parametrize("name", TARGET_US)
def test_current_stream_and_storage(name: str) -> None:
    cpu = make_inputs(name)
    inputs = [t.to("npu") for t in cpu]
    prepared = solution.prepare(inputs)
    expected = oracle(cpu)
    streams = [torch.npu.Stream(), torch.npu.Stream()]
    outputs = []
    for stream in streams:
        stream.wait_stream(torch.npu.current_stream())
        with torch.npu.stream(stream):
            outputs.extend(prepared.run() for _ in range(3))
    for stream in streams:
        stream.synchronize()
    assert len({out.untyped_storage().data_ptr() for out in outputs}) == 6
    for output in outputs:
        _check(output, expected, inputs)
    outputs[0].fill_(0)
    for output in outputs[1:]:
        _check(output, expected, inputs)


@pytest.mark.parametrize("rank", [1, 2])
def test_large_one_layer(rank: int) -> None:
    x = torch.zeros((1, 32768), dtype=torch.int32)
    mapping = torch.tensor([7], dtype=torch.int32)
    cu = torch.tensor([0, 32768], dtype=torch.int32)
    cpu = [x, mapping if rank == 1 else mapping.unsqueeze(0), cu]
    inputs = [t.to("npu") for t in cpu]
    prepared = solution.prepare(inputs)
    _check(prepared.run(), oracle(cpu), inputs)
    x[0, -1] = -(2**31)
    inputs[0].copy_(x)
    _check(prepared.run(), oracle(cpu), inputs)


def test_invalid_inputs_and_recovery() -> None:
    cpu = make_inputs("packed_perf_small")
    inputs = [t.to("npu") for t in cpu]
    x, mapping, cu = inputs
    strided = torch.empty((*x.shape, 2), device=x.device, dtype=x.dtype)[..., 0]
    strided.copy_(x)
    bad_mapping, bad_x, bad_cu = mapping.clone(), x.clone(), cu.clone()
    bad_mapping[0, 0] = -1
    bad_x[0, 0] = 2**31 - 1
    bad_cu[1] = -1
    for invalid, attrs in (
        ([x, mapping], {}),
        (inputs, {"unknown": 1}),
        ([cpu[0], mapping, cu], {}),
        ([x.long(), mapping, cu], {}),
        ([strided, mapping, cu], {}),
        ([x, bad_mapping, cu], {}),
        ([bad_x, mapping, cu], {}),
        ([x, mapping, bad_cu], {}),
    ):
        with pytest.raises((TypeError, ValueError)):
            solution.prepare(invalid, attrs)
    _check(solution.run(inputs, {}), oracle(cpu), inputs)


def test_reject_incompatible_storage() -> None:
    inputs = [t.to("npu") for t in make_inputs("packed_literal")]
    prepared = solution.prepare(inputs)
    x = inputs[0]
    original = x.detach()
    x.set_(x.t())
    with pytest.raises(ValueError, match="contiguous"):
        prepared.run()
    x.set_(original.reshape(-1))
    with pytest.raises(ValueError, match="shapes"):
        prepared.run()
    x.set_(original)
    _check(prepared.run(), oracle(make_inputs("packed_literal")), inputs)


def test_reject_internal_format() -> None:
    # torch_npu 2.10 exposes the configuration property as write-only.
    previous = torch_npu._C._npu_getOption("ALLOW_INTERNAL_FORMAT") == b"enable"
    try:
        torch.npu.config.allow_internal_format = True
        inputs = [t.to("npu") for t in make_inputs("packed_perf_large")]
        packed = torch_npu.npu_format_cast(inputs[0], torch_npu.Format.FRACTAL_NZ)
        if torch_npu.get_npu_format(packed) != torch_npu.Format.FRACTAL_NZ:
            pytest.skip("device did not produce FRACTAL_NZ int32 storage")
        with pytest.raises(ValueError, match="ND"):
            solution.prepare([packed, *inputs[1:]])
    finally:
        torch.npu.config.allow_internal_format = previous
