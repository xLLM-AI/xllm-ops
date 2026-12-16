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

"""Exercise both dense translation paths against an independent CPU oracle."""

import pytest
import torch

torch_npu = pytest.importorskip("torch_npu")
if torch.npu.is_available():
    from xllm_ops.triton.dense_block_table.solution import prepare, run
else:
    pytest.skip("requires an Ascend NPU", allow_module_level=True)


def _reference(x: torch.Tensor, mapping: torch.Tensor) -> torch.Tensor:
    logical = x.cpu().long()
    return mapping.cpu()[..., logical.clamp_min(0)].masked_fill(logical < 0, -1)


def _offset_view(tensor: torch.Tensor, offset: int) -> torch.Tensor:
    storage = torch.empty(tensor.numel() + offset, dtype=tensor.dtype, device="npu")
    view = storage[offset:].view(tensor.shape)
    view.copy_(tensor)
    return view


@pytest.mark.parametrize(
    "rows, columns, layers, blocks",
    [
        (0, 3, 2, 31),
        (3, 0, 0, 31),
        (7, 33, 3, 129),
        (3, 257, 1, 257),
        (257, 3, 0, 5),
        (8, 64, 8, 1024),
        (64, 256, 32, 4096),
        (32, 255, 4, 1021),
        (32, 256, 4, 1021),
        (1, 32767, 0, 4096),
        (1, 32768, 0, 4097),
        (1, 32769, 1, 4097),
    ],
)
def test_translation(rows: int, columns: int, layers: int, blocks: int) -> None:
    # Zero here denotes a rank-one mapping, not a zero-sized layer dimension.
    shape = (layers, blocks) if layers else (blocks,)
    logical = torch.arange(rows * columns, dtype=torch.int32).reshape(rows, columns)
    logical = logical % blocks
    logical[:, ::5] = -(2**31)
    mapping = torch.arange(max(layers, 1) * blocks, dtype=torch.int32).reshape(shape)
    mapping[..., -1] = 2**31 - 1
    x, m = _offset_view(logical, 1), _offset_view(mapping, 3)
    actual = run([x, m], {})
    torch.testing.assert_close(actual.cpu(), _reference(logical, mapping))
    assert actual.device == x.device and actual.is_contiguous()
    torch.testing.assert_close(x.cpu(), logical)
    torch.testing.assert_close(m.cpu(), mapping)


@pytest.mark.parametrize("blocks", [3000, 3001, 4096, 4097])
def test_changing_lengths(blocks: int) -> None:
    m = torch.arange(2 * blocks, dtype=torch.int32, device="npu").view(2, blocks)
    for columns in (1000, 1001, 1002):
        x = torch.full((1, columns), blocks - 1, dtype=torch.int32, device="npu")
        x[:, ::2] = -7
        torch.testing.assert_close(prepare([x, m]).run().cpu(), _reference(x, m))


@pytest.mark.parametrize("rows", [1, 4096])
def test_reuse_on_current_stream(rows: int) -> None:
    x = _offset_view(
        torch.tensor([[0, 1, -1, 0]], dtype=torch.int32).repeat(rows, 1), 1
    )
    m = _offset_view(torch.tensor([[8, 3], [7, 7]], dtype=torch.int32), 2)
    plan = prepare([x, m])
    first = plan.run()
    expected = _reference(x, m)
    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        x.fill_(1)
        m.fill_(42)
        second = plan.run()
        new_x = _offset_view(torch.zeros_like(x), 5)
        new_m = _offset_view(torch.full_like(m, 9), 1)
        x.set_(new_x)
        m.set_(new_m)
        third = plan.run()
    stream.synchronize()
    torch.testing.assert_close(first.cpu(), expected)
    torch.testing.assert_close(second.cpu(), torch.full_like(expected, 42))
    torch.testing.assert_close(third.cpu(), torch.full_like(expected, 9))
    assert (
        len({t.untyped_storage().data_ptr() for t in (x, m, first, second, third)}) == 5
    )


def test_invalid_inputs_then_valid_call() -> None:
    x = torch.tensor([[0, 1], [-1, -9]], dtype=torch.int32, device="npu")
    m = torch.tensor([5, 3], dtype=torch.int32, device="npu")
    for inputs, attributes in [
        ([x], {}),
        ([x, m], {"unknown": 1}),
        ([x.cpu(), m], {}),
        ([x.long(), m], {}),
        ([x.t(), m], {}),
        ([x, -m], {}),
        ([x + 1, m], {}),
        ([x.flatten(), m], {}),
        ([x, m[:0]], {}),
        ([x, m.reshape(1, 1, 2)], {}),
        ([x, m.new_empty((0, 2))], {}),
    ]:
        with pytest.raises((ValueError, TypeError)):
            prepare(inputs, attributes)
    torch.testing.assert_close(run([x, m]).cpu(), _reference(x, m))


@pytest.mark.parametrize("index, name", [(0, "X"), (1, "M")])
def test_reject_internal_storage(index: int, name: str) -> None:
    inputs = [torch.zeros((32, 32), device="npu", dtype=torch.int32) for _ in range(2)]
    try:
        converted = torch_npu.npu_format_cast(
            inputs[index], torch_npu.Format.FRACTAL_NZ
        )
    except RuntimeError as error:
        pytest.skip(f"INT32 FRACTAL_NZ unavailable on this device: {error}")
    fmt = torch_npu.get_npu_format(converted)
    if fmt == torch_npu.Format.ND or not converted.is_contiguous():
        pytest.skip(
            f"need contiguous non-ND storage, got {fmt}, stride={converted.stride()}"
        )
    inputs[index] = converted
    with pytest.raises(ValueError, match=f"{name} must use ND"):
        prepare(inputs)


@pytest.mark.parametrize("index, name", [(0, "X"), (1, "M")])
def test_format_guard(index: int, name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    inputs = [torch.zeros((2, 2), dtype=torch.int32, device="npu") for _ in range(2)]

    def _format(tensor: torch.Tensor) -> torch_npu.Format:
        return (
            torch_npu.Format.FRACTAL_NZ
            if tensor is inputs[index]
            else torch_npu.Format.ND
        )

    monkeypatch.setattr(torch_npu, "get_npu_format", _format)
    with pytest.raises(ValueError, match=f"{name} must use ND"):
        prepare(inputs)
