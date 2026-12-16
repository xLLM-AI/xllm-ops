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

"""Check the host extension in isolation, including on CPU-only build hosts."""

from pathlib import Path
from types import ModuleType

import pytest
import torch
from torch.utils.cpp_extension import load


@pytest.fixture(scope="module")
def native() -> ModuleType:
    source = Path(__file__).resolve().parents[1] / "native_dense.cpp"
    return load(
        name="xllm_dense_block_table", sources=[str(source)], extra_cflags=["-O2"]
    )


@pytest.mark.parametrize("layers", [0, 1, 4])
def test_native_gather(native: ModuleType, layers: int) -> None:
    x = torch.tensor([0, -(2**31), 1, 2, -1], dtype=torch.int32).repeat(8192, 1)
    x = x.flatten()[1:].view(1, -1)
    m = torch.arange(1 + 3 * max(1, layers), dtype=torch.int32)[1:]
    if layers:
        m = m.view(layers, 3)
    expected = m[..., x.long().clamp_min(0)].masked_fill(x < 0, -1)
    first = native.run(x, m)
    x.fill_(0)
    m.fill_(2**31 - 1)
    second = native.run(x, m)
    assert first.is_contiguous() and second.is_contiguous()
    torch.testing.assert_close(first, expected)
    torch.testing.assert_close(second, torch.full_like(expected, 2**31 - 1))
