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

"""Translate logical KV cache block tables on Ascend NPUs."""

from collections.abc import Sequence
from functools import cache
from pathlib import Path
from types import ModuleType

import torch
import torch_npu
import triton
import triton.language as tl

_INT32_MAX = 2**31 - 1
_ND_FORMAT = 2  # ACL_FORMAT_ND
_NATIVE_THRESHOLD = 32768


@cache
def _load_native() -> ModuleType:
    from torch.utils.cpp_extension import load

    return load(
        name="xllm_dense_block_table",
        sources=[str(Path(__file__).resolve().with_name("native_dense.cpp"))],
        extra_cflags=["-O2"],
    )


@triton.jit(do_not_specialize=["numel", "blocks"])
def _translate(
    x_ptr: tl.tensor,
    mapping_ptr: tl.tensor,
    out_ptr: tl.tensor,
    numel: int,
    blocks: int,
    TILE: tl.constexpr,
) -> None:
    layer = tl.program_id(1)
    offsets = tl.program_id(0) * TILE + tl.arange(0, TILE)
    valid = offsets < numel
    logical = tl.load(x_ptr + offsets, mask=valid, other=-1)
    physical = tl.load(
        mapping_ptr + layer * blocks + tl.maximum(logical, 0),
        mask=valid & (logical >= 0),
        other=-1,
    )
    tl.store(out_ptr + layer * numel + offsets, physical, mask=valid)


def _validate(
    inputs: Sequence[torch.Tensor], attributes: dict[str, int] | None
) -> tuple[torch.Tensor, torch.Tensor]:
    if not isinstance(inputs, Sequence):
        raise TypeError("inputs must be a sequence of tensors")
    if len(inputs) != 2:
        raise ValueError("expected two inputs, X and M")
    if attributes is not None and not isinstance(attributes, dict):
        raise TypeError("attributes must be a dictionary")
    if attributes:
        raise ValueError("dense block table does not accept attributes")

    x, mapping = inputs
    for name, tensor in (("X", x), ("M", mapping)):
        if not isinstance(tensor, torch.Tensor) or tensor.dtype != torch.int32:
            raise TypeError(f"{name} must be an int32 tensor")
        if tensor.device.type != "npu" or tensor.device != x.device:
            raise ValueError(f"{name} must be on the same NPU as X")
        if tensor.layout != torch.strided or not tensor.is_contiguous():
            raise ValueError(f"{name} must be contiguous")
        if tensor.numel() > _INT32_MAX:
            raise ValueError(f"{name} exceeds the int32 indexing limit")
        storage_format = torch_npu.get_npu_format(tensor)
        if getattr(storage_format, "value", storage_format) != _ND_FORMAT:
            raise ValueError(f"{name} must use ND storage, got {storage_format}")

    if x.ndim != 2:
        raise ValueError("X must have shape [R, C]")
    if mapping.ndim not in (1, 2) or mapping.numel() == 0:
        raise ValueError("M must have shape [B] or [L, B] with positive dimensions")
    if mapping.ndim == 2 and mapping.size(0) * x.numel() > _INT32_MAX:
        raise ValueError("output exceeds the int32 indexing limit")

    # Synchronize only at preparation. Do not retain host copies of input values.
    if mapping.detach().cpu().min().item() < 0:
        raise ValueError("M contains a negative physical block")
    if x.numel() and x.detach().cpu().max().item() >= mapping.size(-1):
        raise ValueError("X contains a logical block outside M")
    return x, mapping


class Prepared:
    """Keep the original tensors. Updates must preserve layout, shape and range."""

    def __init__(
        self, inputs: Sequence[torch.Tensor], attributes: dict[str, int] | None = None
    ) -> None:
        self._x, self._mapping = _validate(inputs, attributes)
        self._shape = (*self._mapping.shape[:-1], *self._x.shape)
        self._layers = self._mapping.size(0) if self._mapping.ndim == 2 else 1
        self._numel = self._x.numel()
        self._blocks = self._mapping.size(-1)
        self._native = None
        if self._numel * self._layers >= _NATIVE_THRESHOLD:
            self._native = _load_native()
        elif self._numel:
            self._tile = min(4096, triton.next_power_of_2(self._numel))
            self._grid = (triton.cdiv(self._numel, self._tile), self._layers)

    def run(self) -> torch.Tensor:
        """Read current inputs on their current stream and allocate a fresh result."""
        with torch.npu.device(self._x.device):
            if self._native is not None:
                return self._native.run(self._x, self._mapping)
            out = self._x.new_empty(self._shape)
            if self._numel:
                _translate[self._grid](
                    self._x, self._mapping, out, self._numel, self._blocks, self._tile
                )
            return out


def prepare(
    inputs: Sequence[torch.Tensor], attributes: dict[str, int] | None = None
) -> Prepared:
    """Validate X and M once and choose the implementation for this shape."""
    return Prepared(inputs, attributes)


def run(
    inputs: Sequence[torch.Tensor], attributes: dict[str, int] | None = None
) -> torch.Tensor:
    """Validate and translate one logical block table."""
    return prepare(inputs, attributes).run()
