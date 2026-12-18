# Copyright 2026 The xLLM Authors. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run after installing the optional A3 extension."""

import pytest
import torch
import torch.nn.functional as F

npu = pytest.importorskip("torch_npu")
ops = pytest.importorskip("xllm_xvae_a3")


@pytest.fixture(autouse=True)
def internal_formats():
    previous = getattr(torch.npu.config, "allow_internal_format", False)
    torch.npu.config.allow_internal_format = True
    yield
    torch.npu.config.allow_internal_format = previous


def tile(c, t, h, w):
    return npu.npu_format_cast(
        torch.randn(1, c, t, h, w, device="npu", dtype=torch.bfloat16), 32
    )


@pytest.mark.parametrize(
    "c,h,w",
    [
        (320, 140, 124),
        (160, 274, 242),
        (160, 66, 122),
        (320, 72, 124),
        (320, 70, 122),
        (160, 140, 244),
        (160, 138, 242),
        (320, 72, 64),
        (320, 70, 62),
        (160, 140, 124),
        (160, 138, 122),
        (320, 50, 62),
        (160, 92, 124),
    ],
)
def test_conv24(c, h, w):
    x = tile(c, 26, h, w)
    weight = npu.npu_format_cast(
        torch.randn(c, c, 3, 3, 3, device="npu", dtype=x.dtype), 33
    )
    bias = torch.randn(c, device="npu", dtype=x.dtype)
    out = tile(c, 24, h - 2, w - 2)
    ops.conv24(x, weight, bias.float(), out)
    ref = F.conv3d(x, weight, bias)
    torch.testing.assert_close(
        npu.npu_format_cast(out, 30), npu.npu_format_cast(ref, 30), rtol=0, atol=0
    )


def test_planes_and_residual():
    x, y = tile(320, 1, 68, 120), tile(320, 1, 68, 120)
    dst = tile(320, 2, 68, 120)
    ops.copy_planes(x, 0, dst, 0, x.numel())
    ops.residual_add(x, y, dst, x.numel())
    a, b = npu.npu_format_cast(x, 30), npu.npu_format_cast(y, 30)
    torch.testing.assert_close(
        npu.npu_format_cast(dst, 30), torch.cat([a, a + b], 2), rtol=0, atol=0
    )
    with pytest.raises(RuntimeError):
        ops.copy_planes(x, 1, dst, 0, x.numel())
    with pytest.raises(RuntimeError):
        ops.residual_add(a, b, dst, 0)


@pytest.mark.parametrize("height,width", [(136, 120), (136, 240), (96, 120), (88, 120)])
def test_packed_rgb(height, width):
    x = tile(12, 1, height, width)
    ref = (npu.npu_format_cast(x, 30).float() / 2 + 0.5).clamp(0, 1).mul(255).byte()
    ref = (
        ref.view(2, 2, 3, 1, height, width)
        .permute(3, 4, 0, 5, 1, 2)
        .reshape(1, 2 * height, 2 * width, 3)
    )
    indices = torch.arange(12 * width, dtype=torch.int32).reshape(2, width, 2, 3)
    offsets = 2 * (
        (indices // 6 % width) * 16 + (indices // (6 * width)) * 6 + indices % 6
    )
    y = torch.empty_like(ref)
    ops.pack_rgb(x, y, offsets.npu())
    torch.testing.assert_close(y, ref, rtol=0, atol=0)


@pytest.mark.parametrize(
    "c,h,w,r",
    [
        (640, 34, 60, 1),
        (320, 68, 120, 2),
        (160, 136, 240, 2),
        (160, 272, 240, 2),
        (640, 34, 30, 1),
        (320, 68, 60, 2),
        (160, 136, 120, 2),
    ],
)
def test_residual_history(c, h, w, r):
    x = tile(c, 1, h, w)
    saved = tile(c, 1, h, w)
    out = tile(c, 3, h + 2 * r, w + 2 * r)
    gamma = torch.ones(c, 8, device="npu")
    lr = torch.empty(2, 1, c // 16, h, r, 16, device="npu", dtype=x.dtype)
    tb = torch.empty(2, 1, c // 16, r, w, 16, device="npu", dtype=x.dtype)
    old = tile(c, 4, h + 2 * r, w + 2 * r)
    ops.residual_halo(x, out, x, saved, gamma, lr, tb, old, r)
    side = torch.zeros_like(lr[0])
    top = torch.zeros(1, c // 16, r, w + 2 * r, 16, device="npu", dtype=x.dtype)
    ops.fill_halo(out, side, side, top, top, r)
    dense = npu.npu_format_cast(out, 30)
    torch.testing.assert_close(
        dense[:, :, :2], npu.npu_format_cast(old, 30)[:, :, -2:], rtol=0, atol=0
    )
    torch.testing.assert_close(
        npu.npu_format_cast(saved, 30), npu.npu_format_cast(x, 30) * 2, rtol=0, atol=0
    )
    assert dense[:, :, 2, :r].count_nonzero().item() == 0


def test_large_tile_strides_match_narrow_transfers():
    # The VAE8 padded plane exceeds the 16-bit DMA stride. Identical
    # channel vectors must still normalize identically to a smaller plane.
    c = 160
    x = torch.randn(1, c, 1, 1, 1, device="npu", dtype=torch.bfloat16)
    gamma = torch.ones(c, 8, device="npu")
    outputs = []
    for h in (136, 272):
        src = npu.npu_format_cast(x.expand(1, c, 1, h + 2, 242).contiguous(), 32)
        out = tile(c, 3, h + 2, 242)
        ops.masked_norm(src, out, gamma, None, None)
        outputs.append(npu.npu_format_cast(out, 30)[:, :, 2:])
    ref = outputs[0][:, :, :, :1, :1].expand_as(outputs[1])
    torch.testing.assert_close(outputs[1], ref, rtol=0, atol=0)
