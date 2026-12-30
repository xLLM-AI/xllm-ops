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


def add_gamma_add_rms_norm_golden(x1, x2, x3, gamma, eps,
                                  add_gamma_offset):
    dtype = x1.dtype
    dims = tuple(range(x1.dim() - gamma.dim(), x1.dim()))
    if dtype == torch.float16:
        # fp16 keeps native fp16 arithmetic, matching the kernel's fp16 path.
        x = x1 + x2
        x = x + x3
        x_float = x.float()
        adjusted_gamma = (gamma + 1) if add_gamma_offset else gamma
        variance = (x_float * x_float).mean(dim=dims, keepdim=True)
        rstd = torch.rsqrt(variance + eps)
        normalized = (x_float * rstd).to(dtype)
        y = (normalized * adjusted_gamma).to(dtype)
    else:
        # bf16/fp32: the whole computation stays in fp32, only the outputs are
        # rounded to dtype -- no intermediate bf16 round trip.
        acc = x1.float() + x2.float() + x3.float()
        x = acc.to(dtype)
        adjusted_gamma = gamma.float() + (1.0 if add_gamma_offset else 0.0)
        variance = (acc * acc).mean(dim=dims, keepdim=True)
        rstd = torch.rsqrt(variance + eps)
        y = (acc * rstd * adjusted_gamma).to(dtype)
    return y, rstd.float(), x


# (x shape, gamma shape) covers decode, prefill, multi-dimensional gamma, every
# tiling mode and the mode-selection boundaries. AIV core count is 48 on A3, so
# rows <= 48 gives block_factor == 1 (SINGLE_N) and rows > 48 gives block_factor
# >= 2.
CASES = [
    ((1, 1024), (1024,)),
    ((4, 2048), (2048,)),
    ((16, 2048), (2048,)),
    ((16, 5120), (5120,)),
    ((2, 3, 256), (3, 256)),
    ((256, 256), (256,)),        # merge_n: block_factor > 1 and num_col_align <= 2000
    ((256, 2048), (2048,)),      # multi_n for fp16; normal for bf16/fp32
    ((4, 16384), (16384,)),      # split_d: num_col > ub_factor, tiles divide evenly
    ((64, 2049), (2049,)),       # normal (fp16 too) + unaligned 32B tail, block_factor == 2
    ((48, 2048), (2048,)),       # single_n upper edge: rows == AIV core count
    ((49, 2048), (2048,)),       # block_factor 1 -> 2 boundary; multi_n for fp16
    ((4, 15000), (15000,)),      # split_d with a partial column tail tile
    ((64, 2000), (2000,)),       # merge_n boundary: num_col_align == 2000
    ((64, 2001), (2001,)),       # merge_n boundary: num_col_align 2016 > 2000 -> normal
    ((2048, 256), (256,)),       # merge_n inner row_loop > 1
    ((2, 3, 256), (2, 3, 256)),  # gamma rank == x rank: normalize over every dim
    ((4096, 2049), (2049,)),     # large rows: normal inner row_loop > 1, unaligned tail
    ((4, 12289), (12289,)),      # split_d entry boundary: 12288 + 1 (fp16/bf16 ub_factor)
    ((4, 10241), (10241,)),      # split_d entry boundary: 10240 + 1 (fp32 ub_factor)
]


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("add_gamma_offset", [False, True])
@pytest.mark.parametrize("x_shape,gamma_shape", CASES)
def test_add_gamma_add_rms_norm(x_shape, gamma_shape, add_gamma_offset, dtype):
    torch.manual_seed(20261203)
    eps = 1e-6
    x1 = (torch.rand(x_shape, dtype=torch.float32) - 0.5).to(dtype)
    x2 = (torch.rand(x_shape, dtype=torch.float32) - 0.5).to(dtype)
    x3 = (torch.rand(x_shape, dtype=torch.float32) - 0.5).to(dtype)
    gamma = (torch.rand(gamma_shape, dtype=torch.float32) - 0.5).to(dtype)

    y_ref, rstd_ref, x_ref = add_gamma_add_rms_norm_golden(
        x1, x2, x3, gamma, eps, add_gamma_offset)
    y_npu, rstd_npu, x_npu = custom_ops.add_gamma_add_rms_norm_npu(
        x1.npu(),
        x2.npu(),
        x3.npu(),
        gamma.npu(),
        eps,
        add_gamma_offset,
    )
    torch.npu.synchronize()

    if dtype == torch.float16:
        atol = rtol = 1e-3
        # On multi-million-element tensors the rstd reduction order can differ by
        # ~1e-7, which flips the final fp16 rounding by 1-2 ulp on a few elements.
        if x1.numel() >= 1_000_000:
            atol = rtol = 2e-3
    elif dtype == torch.bfloat16:
        atol = rtol = 5e-3
        # split_d rounds the column-partial sum to bf16 before the y pass (same as
        # gamma_add_rms_norm); on huge tensors a last-bit rstd difference can flip
        # the final bf16 rounding by one ulp.
        if x_shape[-1] > 10000 or x1.numel() >= 1_000_000:
            atol = rtol = 1e-2
    else:
        atol = rtol = 1e-5

    assert tuple(rstd_npu.shape) == tuple(rstd_ref.shape)
    torch.testing.assert_close(
        x_npu.cpu().float(), x_ref.float(), atol=atol, rtol=rtol)
    torch.testing.assert_close(
        rstd_npu.cpu().float(), rstd_ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(
        y_npu.cpu().float(), y_ref.float(), atol=atol, rtol=rtol)
