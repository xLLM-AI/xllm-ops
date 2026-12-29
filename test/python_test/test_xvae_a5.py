# Copyright 2026 The xLLM Authors. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compare the four 950PR XVAE operators against PyTorch on device."""

import pytest
import torch
import torch.nn.functional as F

npu = pytest.importorskip("torch_npu")
ops = pytest.importorskip("custom_ops_lib")

pytestmark = pytest.mark.skipif(
    not torch.npu.is_available() or not torch.npu.get_device_name().startswith("Ascend950"),
    reason="XVAE ND operators target Ascend 950",
)


@pytest.fixture
def sample():
    generator = torch.Generator().manual_seed(1481)

    def draw(*shape):
        return torch.randn(shape, generator=generator).to("npu", dtype=torch.bfloat16)

    return draw


@pytest.mark.parametrize("c,t,h,w", [
    (1280, 62, 19, 17), (1280, 62, 36, 32), (640, 62, 70, 62),
    (320, 10, 140, 124), (320, 3, 138, 122),
    (160, 10, 274, 242), (160, 3, 276, 244),
])
def test_conv(sample, c, t, h, w):
    x = sample(1, c, t, h, w)
    weight = sample(c, c, 3, 3, 3) / (27 * c) ** 0.5
    bias = sample(c) * 0.01
    packed = weight.view(c // 16, 16, c // 16, 16, 3, 3, 3).permute(4, 2, 5, 6, 0, 1, 3).contiguous()
    y = x.new_empty((1, c, t - 2, h - 2, w - 2))
    ops.xvae_conv(x, packed, bias, y)
    torch.testing.assert_close(y, F.conv3d(x, weight, bias), atol=0.015625, rtol=0.015625)


@pytest.mark.parametrize("c,t,h,w,halo", [(320, 1, 136, 124, 2), (160, 8, 274, 242, 0)])
def test_norm_and_history(sample, c, t, h, w, halo):
    x = sample(1, c, t, h, w)
    gamma = sample(c)
    y = torch.empty_like(x)
    ops.xvae_rms_norm_silu(x, gamma, y)
    rms = (x.float().square().mean(1, keepdim=True) + 1e-12).rsqrt()
    ref = F.silu((x.float() * rms * gamma.float().view(1, c, 1, 1, 1)).bfloat16())
    torch.testing.assert_close(y, ref, atol=0.015625, rtol=0.015625)

    past = sample(1, c, 2, h + 2 * halo, w)
    top = sample(1, c, t, halo, w) if halo else y
    bottom = sample(1, c, t, halo, w) if halo else y
    joined = y.new_empty((1, c, t + 2, h + 2 * halo, w))
    ops.xvae_join_history(y, top, bottom, past, joined)
    current = torch.cat((top, y, bottom), 3) if halo else y
    assert torch.equal(joined, torch.cat((past, current), 2))


@pytest.mark.parametrize("t", [1, 16, 48])
def test_pack_rgb(sample, t):
    h, w = 272, 240
    x = sample(1, 12, t, h, w)
    offset = torch.arange(12 * w, dtype=torch.int32).view(2, 2, 3, w)
    indices = (offset.permute(0, 3, 1, 2).contiguous() * 2).npu()
    y = x.new_empty((t, 2 * h, 2 * w, 3), dtype=torch.uint8)
    ops.xvae_pack_rgb(x, indices, y)
    pixels = ((x.float() / 2 + 0.5).clamp(0, 1) * 255).byte()
    assert torch.equal(y, pixels.view(2, 2, 3, t, h, w).permute(3, 4, 0, 5, 1, 2).reshape_as(y))
