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

"""Pack valid page prefixes and translate logical pages on Ascend NPUs."""

from collections.abc import Sequence
from functools import cache
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import ModuleType

import torch

_INT32_MAX = 2**31 - 1
_GATHER_ELEMENTS = 32768
_NAMES = ("X", "M", "cu")


@cache
def _load_kernels() -> ModuleType:
    # Task runners may load solution.py by path with no package or PYTHONPATH.
    path = Path(__file__).resolve().with_name("_packed_kernels.py")
    spec = spec_from_file_location("xllm_packed_page_kernels", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {path}")
    kernels = module_from_spec(spec)
    spec.loader.exec_module(kernels)
    return kernels


@cache
def _load_host() -> ModuleType:
    from torch.utils.cpp_extension import load

    return load(
        name="xllm_packed_page_indices_finish",
        sources=[str(Path(__file__).resolve().with_name("finish.cpp"))],
        extra_cflags=["-O2"],
        verbose=False,
    )


def _validate_layout(inputs: Sequence[torch.Tensor], device: torch.device) -> None:
    import torch_npu

    for name, tensor in zip(_NAMES, inputs, strict=True):
        if tensor.dtype != torch.int32:
            raise TypeError(f"{name} must be int32")
        if tensor.device != device:
            raise ValueError("X, M and cu must be on the same NPU")
        if not tensor.is_contiguous() or torch_npu.get_npu_format(tensor) != torch_npu.Format.ND:
            raise ValueError(f"{name} must be contiguous in ND format")
        if tensor.numel() > _INT32_MAX:
            raise ValueError(f"{name} exceeds the int32 indexing limit")


def _validate_values(x: torch.Tensor, mapping: torch.Tensor, cu: torch.Tensor) -> int:
    if x.ndim != 2:
        raise ValueError("X must have shape [R,C]")
    if mapping.ndim not in (1, 2) or mapping.numel() == 0:
        raise ValueError("M must have shape [B] or [L,B] with positive dimensions")
    rows, columns = x.shape
    if cu.shape != (rows + 1,):
        raise ValueError("cu must have shape [R+1]")

    # Take differences as Python integers so even malformed int32 offsets
    # cannot wrap. The offsets and the active slices live only in prepare.
    offsets = cu.cpu().tolist()
    if offsets[0] != 0:
        raise ValueError("cu must start at zero")
    counts = [end - start for start, end in zip(offsets[:-1], offsets[1:], strict=True)]
    if any(count < 0 or count > columns for count in counts):
        raise ValueError("cu must be nondecreasing with increments at most C")
    pages = offsets[-1]
    layers = 1 if mapping.ndim == 1 else mapping.size(0)
    if layers * pages > _INT32_MAX:
        raise ValueError("output exceeds the int32 indexing limit")
    if mapping.amin().item() < 0:
        raise ValueError("M must contain nonnegative physical pages")
    if pages:
        active = torch.cat([x[row, :count] for row, count in enumerate(counts) if count])
        if active.amax().item() >= mapping.size(-1):
            raise ValueError("logical page in an active prefix exceeds M")
    return pages


class Prepared:
    """A fixed-shape plan. Updates to input values must preserve the total page count."""

    def __init__(self, inputs: Sequence[torch.Tensor], attributes: dict[str, int] | None = None) -> None:
        if not isinstance(inputs, Sequence):
            raise TypeError("inputs must be a sequence")
        if len(inputs) != 3:
            raise ValueError("expected X, M and cu")
        if attributes is not None and not isinstance(attributes, dict):
            raise TypeError("attributes must be a dictionary")
        if attributes:
            raise ValueError("packed page indices takes no attributes")
        if not all(isinstance(t, torch.Tensor) for t in inputs):
            raise TypeError("X, M and cu must be tensors")
        self._inputs = tuple(inputs)
        x, mapping, cu = self._inputs
        self._device = x.device
        if self._device.type != "npu":
            raise ValueError("NPU inputs required")
        _validate_layout(self._inputs, self._device)
        self._shapes = tuple(t.shape for t in self._inputs)
        self._pages = _validate_values(x, mapping, cu)
        self._shape = (*mapping.shape[:-1], self._pages)
        if not self._pages:
            return

        kernels = _load_kernels()

        rows, columns = x.shape
        layers = 1 if mapping.ndim == 1 else mapping.size(0)
        blocks = mapping.size(-1)
        self._host = _load_host() if layers * self._pages >= _GATHER_ELEMENTS else None
        block = 256 if self._host else min(256, max(64, 1 << (columns - 1).bit_length()))
        chunks = (columns + block - 1) // block
        self._grid = (rows * chunks, 1 if self._host else layers, 1)
        kernel = kernels.pack_indices if self._host else kernels.translate
        self._launch = kernel[self._grid]
        self._constants = (columns, blocks, self._pages, chunks, block)
        self._compiled = None

    def _dispatch(self, *tensors: torch.Tensor) -> None:
        import triton

        # A set_ can change alignment. Re-enter the JIT dispatcher on a new
        # input address. Fresh empty() allocations always have offset zero.
        inputs = tensors[:2] if self._host else tensors[:3]
        addresses = tuple(t.data_ptr() for t in inputs)
        compiled = self._compiled
        if compiled is None or compiled[0] != addresses:
            kernel = self._launch(*tensors, *self._constants)
            self._compiled = (addresses, kernel[self._grid])
        else:
            stream = triton.runtime.driver.active.get_current_stream(self._device.index)
            compiled[1](*tensors, stream=stream)

    def run(self) -> torch.Tensor:
        """Return an independent output on the current stream of the input NPU."""
        x, mapping, cu = self._inputs
        if (x.shape, mapping.shape, cu.shape) != self._shapes:
            raise ValueError("input shapes changed, call prepare again")
        _validate_layout(self._inputs, self._device)
        if not self._pages:
            return torch.empty(self._shape, dtype=torch.int32, device=self._device)

        with torch.npu.device(self._device):
            if self._host:
                indices = torch.empty(self._pages, dtype=torch.int64, device=self._device)
                padding = torch.empty(self._pages, dtype=torch.bool, device=self._device)
                self._dispatch(x, cu, indices, padding)
                return self._host.finish(mapping, indices, padding)
            output = torch.empty(self._shape, dtype=torch.int32, device=self._device)
            self._dispatch(x, mapping, cu, output)
            return output


def prepare(inputs: Sequence[torch.Tensor], attributes: dict[str, int] | None = None) -> Prepared:
    """Validate X, M and cu once, and select the kernel for this output size."""
    return Prepared(inputs, attributes)


def run(inputs: Sequence[torch.Tensor], attributes: dict[str, int] | None = None) -> torch.Tensor:
    """Validate inputs and return the packed physical page indices."""
    return prepare(inputs, attributes).run()
