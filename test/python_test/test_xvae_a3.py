# Copyright 2026 The xLLM Authors. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check the packed A3 ACLNN operators against PyTorch references."""

import pytest
import torch
import torch.nn.functional as F

npu = pytest.importorskip("torch_npu")
ops = pytest.importorskip("custom_ops_lib")

pytestmark = pytest.mark.skipif(
    not torch.npu.is_available() or not torch.npu.get_device_name().startswith("Ascend910_93"),
    reason="XVAE kernels target Ascend A3",
)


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
        (320, 34, 44),
        (160, 60, 84),
        (320, 22, 26),
        (160, 36, 52),
    ],
)
@pytest.mark.parametrize("frames", [24, 8, 1])
def test_conv(c, h, w, frames):
    x = tile(c, frames + 2, h, w)
    weight = npu.npu_format_cast(
        torch.randn(c, c, 3, 3, 3, device="npu", dtype=x.dtype), 33
    )
    bias = torch.randn(c, device="npu", dtype=x.dtype)
    out = tile(c, frames, h - 2, w - 2)
    ops.xvae_conv(x, weight, bias.float(), out)
    ref = F.conv3d(x, weight, bias)
    torch.testing.assert_close(
        npu.npu_format_cast(out, 30), npu.npu_format_cast(ref, 30), rtol=0, atol=0
    )


def test_residual_add():
    x, y = tile(320, 1, 68, 120), tile(320, 1, 68, 120)
    dst = tile(320, 1, 68, 120)
    ops.xvae_residual_add(x, y, dst)
    a, b = npu.npu_format_cast(x, 30), npu.npu_format_cast(y, 30)
    torch.testing.assert_close(npu.npu_format_cast(dst, 30), a + b, rtol=0, atol=0)


@pytest.mark.parametrize("height,width", [(136, 120), (136, 240), (96, 120), (88, 120), (56, 80), (32, 48), (88, 160), (56, 96)])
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
    ops.xvae_pack_rgb(x, offsets.npu(), y)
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
    ops.xvae_residual_halo(x, gamma, x, old, r, out, saved, lr, tb)
    side = torch.zeros_like(lr[0])
    top = torch.zeros(1, c // 16, r, w + 2 * r, 16, device="npu", dtype=x.dtype)
    ops.xvae_fill_halo(out, side, side, top, top, r)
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
        ops.xvae_masked_norm(src, gamma, None, None, out)
        outputs.append(npu.npu_format_cast(out, 30)[:, :, 2:])
    ref = outputs[0][:, :, :, :1, :1].expand_as(outputs[1])
    torch.testing.assert_close(outputs[1], ref, rtol=0, atol=0)


def test_conv_rejects_invalid_geometry():
    c, h, w = 160, 66, 122
    x = tile(c, 26, h, w)
    weight = npu.npu_format_cast(
        torch.randn(c, c, 3, 3, 3, device="npu", dtype=x.dtype), 33
    )
    bias = torch.zeros(c, device="npu")
    with pytest.raises(RuntimeError, match="input length"):
        ops.xvae_conv(tile(c, 6, h, w), weight, bias, tile(c, 4, h - 2, w - 2))
    with pytest.raises(RuntimeError, match="output shape"):
        ops.xvae_conv(x, weight, bias, tile(c, 24, w - 2, h - 2))
    with pytest.raises(RuntimeError, match="bias"):
        ops.xvae_conv(x, weight, bias.view(2, -1), tile(c, 24, h - 2, w - 2))


@pytest.mark.parametrize(
    "c,h,w,r", [(1280, 17, 15, 2), (640, 34, 60, 2), (320, 136, 120, 1)]
)
def test_upsample_and_shortcut(c, h, w, r):
    # Repeat the halo as well as the image, then compare the phase order
    # against a dense channel-to-space rearrangement.
    t = 2
    src = tile(c, t, h + 2, w + 2)
    dense = npu.npu_format_cast(src, 30)
    packed = (
        dense.view(c // 16, 16, t, h + 2, w + 2).permute(2, 0, 3, 4, 1).contiguous()
    )
    out = tile(c, t, 2 * h + 4, 2 * w + 4)
    rows = torch.arange((w + 2) * 16, dtype=torch.int32).view(-1, 16)
    offsets = rows.repeat_interleave(2, 0).repeat(2, 1) * 2
    ops.xvae_repeat_rows(packed, offsets.npu(), out)
    expected = dense.repeat_interleave(2, 3).repeat_interleave(2, 4)
    torch.testing.assert_close(npu.npu_format_cast(out, 30), expected, rtol=0, atol=0)

    x = tile(c, t, h, w)
    y = tile(c // 2, r + 1, 2 * h + 2, 2 * w + 2)
    z = tile(c // 2, r + 1, 2 * h, 2 * w)
    col = torch.arange(2 * w, dtype=torch.int32)
    row = torch.arange(2, dtype=torch.int32)[:, None]
    lanes = torch.arange(2 * r * 16, dtype=torch.int32).view(2 * r, 1, 1, 16)
    pixels = (2 * row + col % 2) * w + col // 2
    indices = (pixels[None, :, :, None] * 16 + lanes // (2 * r)) * 2
    ops.xvae_phase_add(x, y, indices.npu(), r, z)
    shortcut = npu.npu_format_cast(x, 30).view(r, 2, 2, -1, t, h, w)
    shortcut = shortcut.permute(3, 4, 0, 5, 1, 6, 2).reshape(1, -1, t * r, 2 * h, 2 * w)
    shortcut = shortcut[:, :, r - 1 :].repeat_interleave(2 * r, 1)
    expected = shortcut + npu.npu_format_cast(y, 30)[:, :, :, 1:-1, 1:-1]
    torch.testing.assert_close(npu.npu_format_cast(z, 30), expected, rtol=0, atol=0)
