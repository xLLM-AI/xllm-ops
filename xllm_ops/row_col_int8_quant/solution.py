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

"""PyTorch NPU entry points for independent row and column INT8 quantization."""

from __future__ import annotations

import os
from collections.abc import Sequence
from functools import cache
from pathlib import Path
from typing import Protocol

import torch

_DEFAULT_EXTENSION = Path(__file__).resolve().parent / "build_out/librow_col_torch.so"
_EXTENSION_ENV = "XLLM_ROW_COL_INT8_QUANT_EXTENSION"

Outputs = tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
Attributes = dict[str, object] | None


def _input(inputs: Sequence[torch.Tensor], attributes: Attributes) -> torch.Tensor:
    if attributes is not None and not isinstance(attributes, dict):
        raise TypeError("attributes must be a dictionary")
    if attributes:
        raise ValueError("RowColInt8Quant accepts no attributes")
    if not isinstance(inputs, (list, tuple)) or len(inputs) != 1:
        raise ValueError("expected one input matrix")
    x = inputs[0]
    if not isinstance(x, torch.Tensor):
        raise TypeError("x must be a tensor")
    if x.device.type != "npu":
        raise ValueError("x must be on an NPU")
    return x


def _extension_path() -> Path:
    override = os.environ.get(_EXTENSION_ENV)
    path = _DEFAULT_EXTENSION if override is None else Path(override).expanduser().resolve()
    if not path.is_file():
        raise RuntimeError(
            f"PyTorch extension not found at {path}. Build bindings/ as described in README.md "
            f"or set {_EXTENSION_ENV} to the full path of librow_col_torch.so."
        )
    return path


@cache
def _load_extension() -> None:
    torch.ops.load_library(str(_extension_path()))


@cache
def _op_api() -> str:
    # Multiple packages can install libcust_opapi.so. Use the vendor selected
    # for RowColInt8Quant, in the same order as the CANN search path.
    vendor = os.environ.get("ASCEND_CUSTOM_OPP_PATH", "").split(os.pathsep, 1)[0]
    library = Path(vendor) / "op_api/lib/libcust_opapi.so"
    if not vendor or not library.is_file():
        raise RuntimeError("Put the installed RowColInt8Quant vendor first in ASCEND_CUSTOM_OPP_PATH")
    return str(library.resolve())


class _NativePlan(Protocol):
    def run(self) -> Outputs: ...
    def outputs(self) -> Outputs: ...
    def workspace_bytes(self) -> int: ...


class Prepared:
    """Reusable direct launch. Use one plan per stream, and copy results to retain them."""

    def __init__(self, plan: _NativePlan) -> None:
        self._plan = plan

    @property
    def outputs(self) -> Outputs:
        return self._plan.outputs()

    @property
    def workspace_bytes(self) -> int:
        return self._plan.workspace_bytes()

    def run(self) -> Outputs:
        """Launch all three stages on the current stream using the same buffers."""
        return self._plan.run()

    __call__ = run


def prepare(inputs: Sequence[torch.Tensor], attributes: Attributes = None) -> Prepared:
    """Validate the input and allocate outputs and scratch for direct launches."""
    x = _input(inputs, attributes)
    _load_extension()
    return Prepared(torch.classes.cann_community.RowColInt8QuantPlan(x))


def run_direct(inputs: Sequence[torch.Tensor], attributes: Attributes = None) -> Outputs:
    """Cross-check the ACLNN result using three separate Ascend C launches."""
    return prepare(inputs, attributes).run()


def run(inputs: Sequence[torch.Tensor], attributes: Attributes = None) -> Outputs:
    """Run the two-stage ACLNN API with fresh qRow, qCol, rowAbsmax and colAbsmax."""
    x = _input(inputs, attributes)
    _load_extension()
    return torch.ops.cann_community.row_col_int8_quant_aclnn(x, _op_api())


run_aclnn = run


def aclnn_workspace_bytes() -> int:
    """Return the last ACLNN workspace query in this process after synchronization."""
    _load_extension()
    return torch.ops.cann_community.row_col_int8_quant_workspace_bytes()
