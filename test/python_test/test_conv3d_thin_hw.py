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
"""Tests for the thin-spatial Conv3D rewrite used to recover A3 Conv3DV2 perf.

Equivalence is an algebraic identity, so the correctness tests run on CPU in
float32 with no NPU and no vendor package. The speed test is skipped unless an
NPU is present.

Run::

    pytest -q test/python_test/test_conv3d_thin_hw.py
"""

import pytest
import torch
import torch.nn.functional as F

from conv3d_thin_hw import (
    conv3d_auto,
    conv3d_folded,
    fold_kd1_view,
    fold_kd_only,
    is_beneficial,
    is_beneficial_temporal,
    is_beneficial_kd1,
)

ATOL = 2e-5
RTOL = 1e-4

# (Cin, Cout, D, H, W, kd, kh, kw, pad_d, pad_h, pad_w)
SHAPES = [
    (8, 8, 11, 6, 7, 3, 3, 3, 2, 0, 0),   # JoyOV2 shape-1 geometry, thin spatial
    (8, 8, 6, 6, 7, 3, 3, 3, 2, 0, 0),    # thin spatial, short temporal
    (8, 8, 5, 4, 5, 1, 1, 1, 0, 0, 0),    # pointwise
    (6, 8, 7, 8, 10, 3, 1, 1, 2, 0, 0),   # temporal only
    (6, 8, 7, 8, 10, 3, 1, 1, 0, 0, 0),   # temporal only, no D pad (kh == 1 fold)
    (4, 6, 4, 9, 12, 3, 3, 3, 0, 0, 0),   # no padding at all
    (4, 6, 5, 9, 12, 1, 3, 3, 0, 1, 1),   # spatial padding: must fall back safely
]


def _mk(shape, seed):
    """shape is an entry from SHAPES: (Cin, Cout, D, H, W, kd, kh, kw, pd, ph, pw)."""
    cin, cout, d, h, w, kd, kh, kw, _pd, _ph, _pw = shape
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(1, cin, d, h, w, generator=g) * 0.5
    wt = torch.randn(cout, cin, kd, kh, kw, generator=g) * 0.05
    return x, wt


@pytest.mark.parametrize("idx", range(len(SHAPES)))
def test_conv3d_auto_matches_reference(idx):
    """conv3d_auto must reproduce F.conv3d whether or not the rewrite engages."""
    cin, cout, d, h, w, kd, kh, kw, pd, ph, pw = SHAPES[idx]
    x, wt = _mk(SHAPES[idx], 100 + idx)
    ref = F.conv3d(x, wt, None, 1, (pd, ph, pw))
    got = conv3d_auto(x, wt, None, 1, (pd, ph, pw))
    assert got.shape == ref.shape
    assert torch.allclose(got, ref, atol=ATOL, rtol=RTOL)


@pytest.mark.parametrize("idx", range(len(SHAPES)))
def test_fold_kd_only_matches_reference(idx):
    cin, cout, d, h, w, kd, kh, kw, pd, ph, pw = SHAPES[idx]
    if ph or pw:
        pytest.skip("fold variants take spatial padding 0 and fall back otherwise")
    x, wt = _mk(SHAPES[idx], 200 + idx)
    ref = F.conv3d(x, wt, None, 1, (pd, ph, pw))
    got = fold_kd_only(x, wt, padding=(pd, ph, pw))
    assert got.shape == ref.shape
    assert torch.allclose(got, ref, atol=ATOL, rtol=RTOL)


@pytest.mark.parametrize("idx", range(len(SHAPES)))
def test_fold_kd_and_kh_matches_reference(idx):
    cin, cout, d, h, w, kd, kh, kw, pd, ph, pw = SHAPES[idx]
    if ph or pw:
        pytest.skip("fold variants take spatial padding 0 and fall back otherwise")
    x, wt = _mk(SHAPES[idx], 300 + idx)
    ref = F.conv3d(x, wt, None, 1, (pd, ph, pw))
    got = conv3d_folded(x, wt, padding=(pd, ph, pw))
    assert got.shape == ref.shape
    assert torch.allclose(got, ref, atol=ATOL, rtol=RTOL)


@pytest.mark.parametrize(
    "cin,cout,d,h,w,kd,kh,kw,expect",
    [
        (1024, 1024, 61, 4, 5, 1, 1, 1, True),    # JoyOV2 pointwise: merge is a view
        (1024, 1024, 61, 4, 5, 3, 1, 1, False),   # kd>1 must not use the view path
        (1024, 1024, 61, 4, 5, 1, 3, 3, False),   # kh>1 needs the fold bookkeeping
        (64, 64, 61, 4, 5, 1, 1, 1, False),       # below the channel gate
    ],
)
def test_kd1_gate(cin, cout, d, h, w, kd, kh, kw, expect):
    x = torch.zeros(1, cin, d, h, w)
    wt = torch.zeros(cout, cin, kd, kh, kw)
    assert is_beneficial_kd1(x, wt, (0, 0, 0)) is expect


def test_gate_matches_measured_geometry():
    """Held in: JoyOV2 thin shapes. Held out: shapes measured to regress."""
    thin = (torch.zeros(1, 1280, 61, 6, 7), torch.zeros(1280, 1280, 3, 3, 3), (2, 0, 0))
    wide = (torch.zeros(1, 1280, 26, 10, 12), torch.zeros(1280, 1280, 3, 3, 3), (0, 0, 0))
    big = (torch.zeros(1, 640, 26, 18, 22), torch.zeros(640, 640, 3, 3, 3), (0, 0, 0))
    assert is_beneficial(*thin)
    assert not is_beneficial(*wide)   # measured +13% slower
    assert not is_beneficial(*big)    # measured +40% slower


@pytest.mark.parametrize(
    "cin,cout,d,h,w,kd,kh,kw,pad,expect",
    [
        # kh == 1 means Ho == H: the fold adds no FLOPs, so M=80 is worth rewriting
        (1280, 2560, 26, 8, 10, 3, 1, 1, (0, 0, 0), True),   # measured -38.3%
        (1280, 2560, 14, 8, 10, 3, 1, 1, (0, 0, 0), True),   # measured -45.6%
        # padding D reintroduces the copy that the fold was saving
        (1280, 2560, 25, 8, 10, 3, 1, 1, (2, 0, 0), False),  # measured +1.6%
        # mAL1 is already 256 at Ho*Wo = 320, so a longer M axis buys nothing
        (640, 1280, 26, 16, 20, 3, 1, 1, (0, 0, 0), False),  # measured +34.9%
        # kh > 1 is the is_beneficial path, not this one
        (1280, 1280, 61, 6, 7, 3, 3, 3, (2, 0, 0), False),
        # kd == 1 has nothing to fold
        (1280, 1280, 61, 8, 10, 1, 1, 1, (0, 0, 0), False),
    ],
)
def test_temporal_gate(cin, cout, d, h, w, kd, kh, kw, pad, expect):
    x = torch.zeros(1, cin, d, h, w)
    wt = torch.zeros(cout, cin, kd, kh, kw)
    assert is_beneficial_temporal(x, wt, pad) is expect


def test_temporal_gate_needs_merged_rows():
    """A short clip cannot amortise the rearrange even with kh == 1."""
    x = torch.zeros(1, 1280, 3, 8, 10)
    wt = torch.zeros(2560, 1280, 3, 1, 1)
    assert not is_beneficial_temporal(x, wt, (0, 0, 0))


def test_decision_cache_is_geometry_keyed():
    """The cached choice must not leak across shapes with the same weight."""
    from conv3d_thin_hw import _DECISIONS

    thin = torch.zeros(1, 320, 31, 6, 7)
    wide = torch.zeros(1, 320, 4, 40, 40)
    wt = torch.zeros(320, 320, 3, 3, 3)
    _DECISIONS.clear()
    assert conv3d_auto(thin, wt) is not None
    assert conv3d_auto(wide, wt) is not None
    assert len(_DECISIONS) == 2
    assert _DECISIONS[(thin.shape, wt.shape, thin.dtype, wt.dtype, (0, 0, 0))] is not None
    assert _DECISIONS[(wide.shape, wt.shape, wide.dtype, wt.dtype, (0, 0, 0))] is None


def test_non_gated_shape_is_bitwise_untouched():
    cin, cout, d, h, w, kd, kh, kw, pd, ph, pw = 64, 64, 8, 18, 22, 3, 3, 3, 0, 0, 0
    x, wt = _mk((64, 64, 8, 18, 22, 3, 3, 3, 0, 0, 0), 7)
    ref = F.conv3d(x, wt, None, 1, (pd, ph, pw))
    assert not is_beneficial(x, wt, (pd, ph, pw))
    assert torch.equal(conv3d_auto(x, wt, None, 1, (pd, ph, pw)), ref)


def test_bias_dtype_mismatch_goes_to_the_reference():
    """torch_npu rejects bf16 input + fp32 bias in eager; do not rewrite around it."""
    x, wt = _mk((8, 8, 6, 6, 7, 3, 3, 3, 2, 0, 0), 21)
    bias = torch.zeros(8, dtype=torch.float64)
    assert x.dtype == torch.float32
    with pytest.raises(Exception) as ref_exc:
        F.conv3d(x, wt, bias, 1, (2, 0, 0))
    # the wrapper must surface the reference error, not one of its own
    with pytest.raises(Exception) as auto_exc:
        conv3d_auto(x, wt, bias, 1, (2, 0, 0))
    assert type(auto_exc.value) is type(ref_exc.value)
    assert str(auto_exc.value) == str(ref_exc.value)


def test_rejected_rewrite_falls_back_to_reference():
    """A rewrite that cannot run must degrade to exactly what F.conv3d returns."""
    import conv3d_thin_hw as mod

    x, wt = _mk((128, 128, 24, 6, 7, 3, 3, 3, 2, 0, 0), 22)
    pad = (2, 0, 0)
    assert mod._decision(x, wt, pad) is mod.fold_kd_only  # the gate does engage

    def boom(*args, **kwargs):
        raise RuntimeError("simulated backend rejection")

    saved = mod._DECISIONS.copy()
    mod._DECISIONS.clear()
    mod._DECISIONS[(x.shape, wt.shape, x.dtype, wt.dtype, pad)] = boom
    try:
        got = conv3d_auto(x, wt, None, 1, pad)
    finally:
        mod._DECISIONS.clear()
        mod._DECISIONS.update(saved)
    assert torch.equal(got, F.conv3d(x, wt, None, 1, pad))


def test_fold_kd1_view_matches_conv3d():
    x, wt = _mk((16, 32, 9, 4, 5, 1, 1, 1, 0, 0, 0), 11)
    ref = F.conv3d(x, wt, None, 1, (0, 0, 0))
    assert torch.allclose(fold_kd1_view(x, wt), ref, atol=ATOL, rtol=RTOL)


def test_fold_kd1_view_with_padding_matches_conv3d():
    x, wt = _mk((16, 32, 9, 4, 5, 1, 1, 1, 1, 1, 1), 12)
    ref = F.conv3d(x, wt, None, 1, (1, 1, 1))
    got = fold_kd1_view(x, wt, padding=(1, 1, 1))
    assert got.shape == ref.shape
    assert torch.allclose(got, ref, atol=ATOL, rtol=RTOL)


def test_device_speedup_when_available():
    """Reports the measured gain on NPU; skipped on CPU-only hosts."""
    torch_npu = pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("no NPU device")
    x, wt = _mk((1280, 1280, 61, 6, 7, 3, 3, 3, 2, 0, 0), 3)
    x, wt = x.to(torch.bfloat16).to("npu:0"), wt.to(torch.bfloat16).to("npu:0")
    pad = (2, 0, 0)
    ref = F.conv3d(x, wt, None, 1, pad)
    got = conv3d_auto(x, wt, None, 1, pad)
    assert got.shape == ref.shape
    # bf16 reduction-order rounding only; fp32 agreement is covered by the CPU tests
    assert (ref.float() - got.float()).abs().max().item() < 0.1

    def ms(fn):
        for _ in range(3):
            fn()
        torch.npu.synchronize()
        e0, e1 = torch_npu.npu.Event(True), torch_npu.npu.Event(True)
        e0.record()
        for _ in range(5):
            fn()
        e1.record()
        torch.npu.synchronize()
        return e0.elapsed_time(e1) / 5

    base = ms(lambda: F.conv3d(x, wt, None, 1, pad))
    fast = ms(lambda: conv3d_auto(x, wt, None, 1, pad))
    assert fast < base, f"rewrite regressed: {base:.1f} -> {fast:.1f} ms"
