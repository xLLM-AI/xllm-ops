#!/usr/bin/env python3
# Copyright 2026 The xLLM Authors. All Rights Reserved.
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

import pytest
import torch


torch_npu = pytest.importorskip("torch_npu")
custom_ops = pytest.importorskip("custom_ops")

DEVICE = torch.device("npu:0")
ATOL = 1.0 / 256
RTOL = 1.0 / 64

# (M, N, is_broadcast): flat [M, N] gate plus [M, 1] row-broadcast gate.
CASES = [
    (1, 1536, False),
    (1, 1536, True),
    (4, 128, False),
    (4, 128, True),
    (4, 2048, False),
    (4, 2048, True),
    (16, 4096, False),
    (16, 4096, True),
    (4, 16384, False),
    (4, 16384, True),
    (3, 144, False),
    (3, 144, True),
    (5, 1008, False),
    (5, 1008, True),
    (8192, 128, False),
    (8192, 128, True),
    (4096, 2048, False),
    (4096, 2048, True),
]


def _case_id(m, n, is_broadcast):
    return "{}-{}x{}".format("broadcast" if is_broadcast else "flat", m, n)


CASE_IDS = [_case_id(*item) for item in CASES]


@pytest.mark.parametrize("m,n,is_broadcast", CASES, ids=CASE_IDS)
def test_sigmoid_mul_accuracy(m, n, is_broadcast):
    torch.manual_seed(20261224)
    x = (torch.rand((m, n), dtype=torch.float32) * 6.0 - 3.0).to(
        torch.bfloat16)
    gate_shape = (m, 1) if is_broadcast else (m, n)
    gate = (torch.rand(gate_shape, dtype=torch.float32) * 4.0 - 2.0).to(
        torch.bfloat16)

    ref = (x.double() * torch.sigmoid(gate.double())).float()
    out = custom_ops.sigmoid_mul_npu(x.to(DEVICE), gate.to(DEVICE))
    torch.npu.synchronize()

    assert out.dtype == torch.bfloat16
    assert tuple(out.shape) == (m, n)
    torch.testing.assert_close(
        out.cpu().float(), ref, atol=ATOL, rtol=RTOL)


def test_sigmoid_mul_empty_tensor():
    for gate_shape in ((0, 128), (0, 1)):
        x = torch.empty((0, 128), dtype=torch.bfloat16, device=DEVICE)
        gate = torch.empty(gate_shape, dtype=torch.bfloat16, device=DEVICE)
        out = custom_ops.sigmoid_mul_npu(x, gate)
        torch.npu.synchronize()
        assert out.dtype == torch.bfloat16
        assert tuple(out.shape) == (0, 128)


@pytest.mark.parametrize(
    "x_shape,gate_shape,x_dtype,gate_dtype",
    [
        ((4, 64), (4, 64), torch.bfloat16, torch.bfloat16),
        ((4, 1000), (4, 1000), torch.bfloat16, torch.bfloat16),
        ((4, 17408), (4, 17408), torch.bfloat16, torch.bfloat16),
        ((4, 0), (4, 0), torch.bfloat16, torch.bfloat16),
        ((1, 4, 128), (1, 4, 128), torch.bfloat16, torch.bfloat16),
        ((4, 256), (4, 256, 1), torch.bfloat16, torch.bfloat16),
        ((4, 256), (3, 256), torch.bfloat16, torch.bfloat16),
        ((4, 256), (4, 2), torch.bfloat16, torch.bfloat16),
        ((4, 256), (3, 1), torch.bfloat16, torch.bfloat16),
        ((4, 256), (4, 256), torch.float32, torch.float32),
        ((4, 256), (4, 256), torch.bfloat16, torch.float32),
    ],
    ids=[
        "n_below_min",
        "n_unaligned",
        "n_above_max",
        "n_zero",
        "rank_3d",
        "gate_rank_3d",
        "gate_m_mismatch",
        "gate_n_invalid",
        "broadcast_m_mismatch",
        "fp32_dtype",
        "gate_dtype_mismatch",
    ],
)
def test_sigmoid_mul_rejects_invalid_inputs(
        x_shape, gate_shape, x_dtype, gate_dtype):
    x = torch.empty(x_shape, dtype=x_dtype, device=DEVICE)
    gate = torch.empty(gate_shape, dtype=gate_dtype, device=DEVICE)
    with pytest.raises(RuntimeError, match="GetWorkspaceSize failed"):
        custom_ops.sigmoid_mul_npu(x, gate)
