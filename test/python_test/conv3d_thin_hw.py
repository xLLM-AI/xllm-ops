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
"""Drop-in rewrite for thin-spatial 3D convolutions on Ascend910_93 (A3).

Background
----------
A3's Conv3DV2 derives the matmul M axis from a single output frame (``ho * wo``).
For JoyOV2 VAE latents the temporal axis is long while each frame is tiny
(``D=61..63`` but ``H*W = 20``), which caps ``mAL1`` at 32 and forces 32x32 MMA
tiles.  Measured on host102 that shape sustains only ~37 TF/s while the same op
with ``H*W = 320`` reaches ~290 TF/s.

Fix
---
Fold the ``kd`` and ``kh`` taps into the input channel axis.  The remaining
kernel is ``(1, 1, kw)``, so ``kH == 1`` no longer spans rows and the output
``(d, h)`` axes can be stacked into one row axis.  ``singleCoreM`` then grows
from ``ho * wo`` to ``Do * Ho * Wo`` without any FLOP inflation and without
guard rows, because K stays ``Cin * kd * kh * kw``.

Measured on host102 (BF16, same-process back-to-back, including the cost of
materialising the folded input): 2960 us -> 1495 us, i.e. 2.04x on
``conv_1280_61_6_7_1280_3_3_3_2_0_0``.  The rewrite is only a win for thin
spatial extents with fat channels; on ``H*W = 80`` and above it is *slower*, so
callers must gate it (see :func:`is_beneficial`).

Usage
-----
Replace the gated ``F.conv3d`` calls in the model with::

    from conv3d_thin_hw import conv3d_auto
    y = conv3d_auto(x, weight, bias=None, stride=1, padding=(2, 0, 0))

``conv3d_auto`` falls back to plain ``F.conv3d`` whenever the rewrite would not
help, so it is safe to apply broadly.

Verified: fp32 relative error ~3e-7 against ``F.conv3d`` for padding D of 0/1/2.
Under BF16 the result is not bit-exact (max relative delta ~0.35%) because the
reduction order changes; validate end to end before shipping.
"""

import torch
import torch.nn.functional as F

# Gate calibrated from measured data (host102, Ascend910_93, BF16, interleaved rounds):
#   Ho*Wo = 20, Cin = 1280  -> -59.0%   (win, kd-only fold)
#   Ho*Wo = 20, Cin =  128  ->  +9.0%   (loss: folded K too small to pay for the copy)
#   Ho*Wo = 80              -> +13.4%   (loss)
#   Ho*Wo = 320             -> +37.9%   (loss)
MAX_THIN_HW = 32
MIN_CHANNELS = 128
# The fold only pays for itself when the merged row axis is long enough to amortise
# the rearrange: measured conv_128_61_6_7 (Do*Ho*Wo = 1260) wins by 23%, while a
# short clip with the same channels (Do*Ho*Wo = 420) loses about 1.9x.
MIN_MERGED_ROWS = 512
# kd-only folds only the temporal taps, which inflates FLOPs by H/Ho but grows M
# (Do*H*Wo instead of Do*Ho*Wo) and halves the rearrange traffic.
# Measured on host102 with interleaved rounds, kd-only beats the double fold at both
# inflation points we have data for: 1.50 (1070.9 vs 1158.8 us) and 1.67 (968.2 vs
# 1030.6 us). 1.75 keeps the verified range and falls back to the double fold above it,
# which is untested territory.
KD_ONLY_MAX_INFLATION = 1.75


def fold_kd1_view(x, weight, bias=None, padding=(0, 0, 0)):
    """kd == 1 fast path: merging D into the row axis is a pure view (no copy).

    In NCDHW the D and H axes are adjacent, so [b,C,D,H,W] already *is*
    [b,C,1,D*H,W]. Folding D into the matmul M axis therefore costs nothing,
    and the same per-frame argument as fold_kd_only shows the windows never
    cross a frame. Only useful for pointwise-style kernels where the original
    M (= ho*wo) is the limiting factor.
    """
    if isinstance(padding, int):
        padding = (padding, padding, padding)
    pad_d, pad_h, pad_w = padding
    b, cin, d, h, wi = x.shape
    cout, _, kd, kh, kw = weight.shape
    if kd != 1:
        raise ValueError("fold_kd1_view requires kd == 1")
    xp = F.pad(x, (pad_w, pad_w, pad_h, pad_h, pad_d, pad_d)) if any(padding) else x.contiguous()
    do, hh = xp.shape[2], xp.shape[3]
    ho = hh - kh + 1
    v = xp.reshape(b, cin, 1, do * hh, xp.shape[4])
    o = F.conv3d(v, weight.reshape(cout, cin, 1, kh, kw), bias, 1, (0, 0, 0))
    o = o[:, :, 0]
    return o.as_strided((b, cout, do, ho, o.shape[3]),
                        (o.stride(0), o.stride(1), hh * o.stride(2), o.stride(2), o.stride(3))
                        ).contiguous()


def is_beneficial(x, weight, padding):
    """Return True when the folded layout is measured to be faster."""
    if x.dim() != 5 or weight.dim() != 5:
        return False
    _, cin, di, hi, wi = x.shape
    cout, cin_w, kd, kh, kw = weight.shape
    if cin != cin_w or kd < 2 or kh < 1:
        return False
    if isinstance(padding, int):
        padding = (padding, padding, padding)
    pad_d, pad_h, pad_w = padding
    if pad_h or pad_w:
        return False
    do = di + 2 * pad_d - kd + 1
    ho = hi - kh + 1
    wo = wi - kw + 1
    if ho * wo > MAX_THIN_HW or do * ho * wo < MIN_MERGED_ROWS:
        return False
    return cin >= MIN_CHANNELS and kw <= wi


def is_beneficial_kd1(x, weight, padding):
    """kd==1 pointwise-style convs: M is tiny and the merge is free, so take it."""
    if x.dim() != 5 or weight.dim() != 5:
        return False
    _, cin, _, hi, wi = x.shape
    cout, cin_w, kd, kh, kw = weight.shape
    if cin != cin_w or kd != 1 or kh != 1 or kw != 1:
        return False
    if hi * wi > MAX_THIN_HW:
        return False
    return cout >= MIN_CHANNELS


def fold_inputs(x, kd, kh, pad_d):
    """[b,C,D,H,W] -> [b, C*kd*kh, Do*Ho, W_in] with channel order (c, t, u)."""
    b, cin, _, _, wi = x.shape
    xp = F.pad(x, (0, 0, 0, 0, pad_d, pad_d)) if pad_d else x
    # window over D (size kd) and over H (size kh); the W axis is left intact for kw
    a = xp.unfold(2, kd, 1).unfold(3, kh, 1)
    # a: [b, C, Do, Ho, W, t, u] -> [b, C, t, u, Do, Ho, W]
    a = a.permute(0, 1, 5, 6, 2, 3, 4).contiguous()
    do, ho = a.shape[4], a.shape[5]
    return a.reshape(b, cin * kd * kh, do * ho, wi), do, ho


def fold_weight(weight, kd, kh):
    """[Co,C,kd,kh,kw] -> [Co, C*kd*kh, 1, 1, kw]; flattening (c,t,u) matches fold_inputs."""
    cout, cin, _, _, kw = weight.shape
    return weight.reshape(cout, cin * kd * kh, 1, 1, kw)


def conv3d_folded(x, weight, bias=None, stride=1, padding=(0, 0, 0)):
    """Same result as F.conv3d but through the (1,1,kw) formulation.

    Only supports stride 1 in every axis; callers must gate on that.
    """
    if isinstance(stride, int):
        stride = (stride, stride, stride)
    if stride != (1, 1, 1):
        raise ValueError("conv3d_folded supports stride 1 only")
    if isinstance(padding, int):
        padding = (padding, padding, padding)
    pad_d, pad_h, pad_w = padding
    if pad_h != 0 or pad_w != 0:
        raise ValueError("conv3d_folded supports spatial padding 0 only")
    cout, cin, kd, kh, kw = weight.shape
    a, do, ho = fold_inputs(x, kd, kh, pad_d)
    w2 = fold_weight(weight, kd, kh)
    out = F.conv3d(a.unsqueeze(2), w2, bias, 1, (0, 0, 0))
    return out.reshape(out.shape[0], cout, do, ho, out.shape[4])


def fold_kd_only(x, weight, bias=None, padding=(0, 0, 0)):
    """Fold kd into channels so the kernel becomes (1, kh, kw).

    Frames are stacked along the row axis. No guard rows are required: frame f owns
    rows [f*H, f*H+H-1] and its Ho useful outputs start at f*H+i (i < Ho), whose window
    ends at f*H+Ho+kh-2 = f*H+H-1, i.e. still inside the frame. Only kh-1 trailing zeros
    are appended so the row count lands on Do*H, then each frame is sliced back to Ho.
    Costs (H/Ho) extra FLOPs but halves the folded input versus folding kh too.
    """
    if isinstance(padding, int):
        padding = (padding, padding, padding)
    pad_d, pad_h, pad_w = padding
    if pad_h or pad_w:
        raise ValueError("fold_kd_only supports spatial padding 0 only")
    b, cin, d, h, wi = x.shape
    cout, _, kd, kh, kw = weight.shape
    xp = F.pad(x, (0, 0, 0, 0, pad_d, pad_d)) if pad_d else x
    do = xp.shape[2] - kd + 1
    a = xp.unfold(2, kd, 1).permute(0, 1, 5, 2, 3, 4).contiguous()
    a = a.reshape(b, cin * kd, do * h, wi).unsqueeze(2)
    a = F.pad(a, (0, 0, 0, kh - 1, 0, 0))
    w2 = weight.reshape(cout, cin * kd, 1, kh, kw)
    o = F.conv3d(a, w2, bias, 1, (0, 0, 0))
    ho = h - kh + 1
    return o.reshape(b, cout, do, h, o.shape[4])[:, :, :, :ho, :].contiguous()


def _pick(x, weight, padding):
    """Choose the rewrite variant from the measured cost model."""
    _, _, _, h, _ = x.shape
    _, _, _, kh, _ = weight.shape
    ho = h - kh + 1
    if ho > 0 and h / ho <= KD_ONLY_MAX_INFLATION:
        return fold_kd_only
    return conv3d_folded


def conv3d_auto(x, weight, bias=None, stride=1, padding=(0, 0, 0)):
    """Drop-in replacement for F.conv3d; applies the rewrite only where it is faster."""
    if stride != 1 and stride != (1, 1, 1):
        return F.conv3d(x, weight, bias, stride, padding)
    if is_beneficial_kd1(x, weight, padding):
        try:
            return fold_kd1_view(x, weight, bias=bias, padding=padding)
        except ValueError:
            pass
    if is_beneficial(x, weight, padding):
        try:
            return _pick(x, weight, padding)(x, weight, bias=bias, padding=padding)
        except ValueError:
            pass
    return F.conv3d(x, weight, bias, stride, padding)
