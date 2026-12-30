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
"""Tests for the ring_attention_merge operator.

ring_attention_merge folds the partial attention outputs of ring attention
(one per K/V block, each normalised by its own exp-sum) into one output:

    m      = max_k row_max_k                        (floored at -3e38)
    w_k    = row_sum_k * exp(row_max_k - m)
    out    = sum_k partial_out_k * w_k / max(sum_k w_k, 1e-30)

partial_out is [blocks, heads, padded_rows, cols] bf16, row_max and row_sum
are [blocks, heads, padded_rows] fp32 and out is [heads, padded_rows, cols]
bf16. A block that saw no key for a row leaves row_max=-inf and row_sum=0
there; a row with no key in any block comes out as zeros.
"""
import os

import pytest
import torch

torch_npu = pytest.importorskip("torch_npu")
custom_ops = pytest.importorskip("custom_ops")

MAX_FLOOR = -3.0e38
SUM_FLOOR = 1.0e-30


def _merge_golden(partial_out, row_max, row_sum):
    """Reference in fp32; the device accumulates in fp32 and rounds once to bf16."""
    po = partial_out.to(torch.float32)
    pm = row_max.to(torch.float32)
    ps = row_sum.to(torch.float32)
    top = pm.amax(dim=0).clamp_min_(MAX_FLOOR)          # [H, P]
    weight = ps * torch.exp(pm - top)                   # [K, H, P], -inf max weighs nothing
    weight = weight / weight.sum(dim=0).clamp_min_(SUM_FLOOR)
    return (po * weight.unsqueeze(-1)).sum(dim=0).to(torch.bfloat16)


def _partials(blocks, heads, padded_rows, cols, empty_rows=0.0, seed=0):
    """Random partials; a fraction of the rows is empty in every block and some rows are
    empty in a random subset of the blocks."""
    generator = torch.Generator().manual_seed(seed)
    shape_out = (blocks, heads, padded_rows, cols)
    shape_stat = (blocks, heads, padded_rows)
    partial_out = (torch.randn(shape_out, generator=generator) * 0.5).to(torch.bfloat16)
    row_max = torch.randn(shape_stat, generator=generator) * 4.0
    row_sum = torch.rand(shape_stat, generator=generator) * 2.0 + 0.5
    if empty_rows > 0.0:
        dead = torch.rand(shape_stat[1:], generator=generator) < empty_rows   # [H, P]
        row_max = torch.where(dead.unsqueeze(0), torch.full_like(row_max, float("-inf")), row_max)
        row_sum = torch.where(dead.unsqueeze(0), torch.zeros_like(row_sum), row_sum)
    # Every block sees a different subset of rows: a tenth of the (block, row) pairs is empty.
    holes = torch.rand(shape_stat, generator=generator) < 0.1
    row_max = torch.where(holes, torch.full_like(row_max, float("-inf")), row_max)
    row_sum = torch.where(holes, torch.zeros_like(row_sum), row_sum)
    return partial_out, row_max, row_sum


@pytest.mark.parametrize(
    "blocks, heads, padded_rows, cols, empty_rows",
    [
        (16, 4, 1024, 128, 0.0),   # the production block count
        (9, 3, 768, 128, 0.1),     # an odd block count with rows that no block attends
        (1, 2, 300, 128, 0.0),     # one block: the merge is the identity on normalised output
        (4, 2, 64, 64, 0.0),       # one vector repeat per row
        (2, 2, 256, 512, 0.0),     # the widest supported row
        (3, 1, 7, 128, 0.0),       # fewer rows than one tile group
    ],
)
def test_ring_attention_merge_npu(blocks, heads, padded_rows, cols, empty_rows):
    try:
        device_id = int(os.getenv("NPU_DEVICE_ID", os.getenv("ASCEND_DEVICE_ID", "0")))
        torch_npu.npu.set_device(device_id)
    except Exception as exc:
        pytest.skip(f"NPU device not available: {exc}")
    partial_out, row_max, row_sum = _partials(blocks, heads, padded_rows, cols, empty_rows, seed=blocks * 100 + cols)
    expected = _merge_golden(partial_out, row_max, row_sum)
    out_npu = custom_ops.ring_attention_merge_npu(
        partial_out.npu(), row_max.npu(), row_sum.npu())
    assert out_npu.shape == (heads, padded_rows, cols)
    assert out_npu.dtype == torch.bfloat16
    out_cpu = out_npu.cpu()
    torch.testing.assert_close(out_cpu, expected, atol=1e-2, rtol=1e-2)
    if empty_rows > 0.0:
        dead = torch.isinf(row_max).all(dim=0)
        assert torch.count_nonzero(out_cpu[dead.to(out_cpu.device)]) == 0


def test_ring_attention_merge_all_empty_rows_are_zero():
    """A row that no block attended comes out as exactly zero, like a single-kernel softmax on a
    fully masked row."""
    try:
        device_id = int(os.getenv("NPU_DEVICE_ID", os.getenv("ASCEND_DEVICE_ID", "0")))
        torch_npu.npu.set_device(device_id)
    except Exception as exc:
        pytest.skip(f"NPU device not available: {exc}")
    blocks, heads, padded_rows, cols = 8, 2, 512, 128
    generator = torch.Generator().manual_seed(7)
    partial_out = (torch.randn((blocks, heads, padded_rows, cols), generator=generator)).to(torch.bfloat16)
    row_max = torch.full((blocks, heads, padded_rows), float("-inf"))
    row_sum = torch.zeros((blocks, heads, padded_rows))
    # Rows 0..63 of every head saw one block; the rest saw none.
    row_max[0, :, :64] = 1.0
    row_sum[0, :, :64] = 1.0
    out_npu = custom_ops.ring_attention_merge_npu(
        partial_out.npu(), row_max.npu(), row_sum.npu()).cpu()
    torch.testing.assert_close(out_npu[:, :64], partial_out[0, :, :64], atol=0.0, rtol=0.0)
    assert torch.count_nonzero(out_npu[:, 64:]) == 0
