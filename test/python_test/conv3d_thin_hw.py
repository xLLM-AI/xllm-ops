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
Fold the temporal taps into the input channel axis.  With ``kd`` moved into the
channels the kernel no longer spans frames, so the ``(d, h)`` axes can be
stacked into one row axis and ``singleCoreM`` grows from ``ho * wo`` to
``Do * H * Wo``.  No guard rows are needed: frame f owns rows
``[f*H, f*H+H-1]`` and its ``Ho`` useful outputs end at ``f*H+H-1``.  K stays
``Cin * kd * kh * kw``, so the price is ``H/Ho`` extra FLOPs (none at all when
``kh == 1``) plus one rearrange pass.

Three variants are dispatched by the gates below: :func:`fold_kd1_view` (kd == 1,
the merge is a pure view and costs nothing), :func:`fold_kd_only` (kd >= 2), and
:func:`conv3d_folded` (kd >= 2 with a tall frame, where folding kh too is cheaper
than the H/Ho inflation).

Measured on host102 (BF16, same-process interleaved, all rearrange and slicing
cost included): 2984 us -> 1490 us on ``conv_1280_61_6_7_1280_3_3_3_2_0_0`` and
673 us -> 415 us on ``conv_1280_26_8_10_2560_3_1_1_0_0_0``.  The rewrite is only a
win for thin spatial extents with fat channels; on ``H*W = 80`` with ``kh = 3`` and
on every ``H*W >= 256`` shape it is *slower*, so callers must gate it.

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
# Temporal-only kernels (kh == 1) are the second case where folding pays: Ho == H, so
# stacking frames onto the row axis adds no FLOPs at all and only costs the copy.
# Measured on host102 (BF16, 15 interleaved rounds):
#   1280x26x8x10 -> 2560, pad (0,0,0):  671.7 -> 414.6 us   -38.3%
#   1280x14x8x10 -> 2560, pad (0,0,0):  529.9 -> 282.8 us   -46.6%
#   1280x25x8x10 -> 2560, pad (2,0,0):  618.9 -> 628.8 us    +1.6%  (the D pad eats it)
#   640x26x16x20 -> 1280, pad (0,0,0):  368.1 -> 496.7 us   +34.9%  (mAL1 already 256)
# Hence: no padding on any axis, and the plain M still below the 256-row MMA block.
MAX_PLAIN_M_TEMPORAL = 256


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


def is_beneficial_temporal(x, weight, padding):
    """kd >= 2 with kh == 1: Ho == H, so the fold costs FLOPs nothing, only the copy."""
    if x.dim() != 5 or weight.dim() != 5:
        return False
    _, cin, di, hi, wi = x.shape
    cout, cin_w, kd, kh, kw = weight.shape
    if cin != cin_w or kd < 2 or kh != 1:
        return False
    if isinstance(padding, int):
        padding = (padding, padding, padding)
    if any(padding):
        return False
    wo = wi - kw + 1
    if wo <= 0 or hi * wo >= MAX_PLAIN_M_TEMPORAL:
        return False
    return cin >= MIN_CHANNELS and (di - kd + 1) * hi * wo >= MIN_MERGED_ROWS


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
    ho = h - kh + 1
    if ho <= 0:
        raise ValueError("kh larger than H")
    do = xp.shape[2] - kd + 1
    # [b, cin, kd, Do, H, W]; the (Do, H) strides are nested so this merge is a view, and
    # the resulting channel order c*kd+t keeps the weight reshape view-only too.
    src = xp.unfold(2, kd, 1).permute(0, 1, 5, 2, 3, 4).reshape(b, cin, kd, do * h, wi)
    rows = do * h
    if kh == 1:
        a = src.contiguous().reshape(b, cin * kd, 1, rows, wi)
    else:
        # Reserve the kh-1 trailing rows while allocating rather than padding after the
        # fact: F.pad on the folded tensor copies it all over again, which measured
        # 138 us of the 290 us input-side overhead on JoyOV2 shape 1.
        buf = torch.empty((b, cin, kd, rows + kh - 1, wi), device=x.device, dtype=x.dtype)
        buf[:, :, :, rows:, :].zero_()
        buf[:, :, :, :rows, :].copy_(src)
        a = buf.reshape(b, cin * kd, 1, rows + kh - 1, wi)
    w2 = weight.reshape(cout, cin * kd, 1, kh, kw)
    o = F.conv3d(a, w2, bias, 1, (0, 0, 0))
    return o.reshape(b, cout, do, h, o.shape[4])[:, :, :, :ho, :].contiguous()


def _pick(x, weight, padding):
    """Choose the rewrite variant from the measured cost model."""
    _, _, _, h, _ = x.shape
    _, _, _, kh, _ = weight.shape
    ho = h - kh + 1
    if ho > 0 and h / ho <= KD_ONLY_MAX_INFLATION:
        return fold_kd_only
    return conv3d_folded


def _choose(x, weight, padding):
    """Return the rewrite for this geometry, or None to keep F.conv3d."""
    if is_beneficial_kd1(x, weight, padding):
        return fold_kd1_view
    if is_beneficial_temporal(x, weight, padding):
        return fold_kd_only
    if is_beneficial(x, weight, padding):
        return _pick(x, weight, padding)
    return None


# The decision is a pure function of the geometry, and a VAE replays the same handful of
# shapes hundreds of times per step.  On this device every extra eager op costs roughly
# 35-65 us regardless of size (a 1280-element bias cast measures 1.7-60 us), so the gate
# arithmetic is worth caching.  Measured gate cost without the cache: ~14 us per call.
_MISSING = object()
_DECISIONS = {}
_DECISION_LIMIT = 2048


def _decision(x, weight, padding):
    key = (x.shape, weight.shape, x.dtype, weight.dtype, padding)
    hit = _DECISIONS.get(key, _MISSING)
    if hit is not _MISSING:
        return hit
    try:
        pick = _choose(x, weight, padding)
    except Exception:
        pick = None
    if len(_DECISIONS) >= _DECISION_LIMIT:
        _DECISIONS.clear()
    _DECISIONS[key] = pick
    return pick


def conv3d_auto(x, weight, bias=None, stride=1, padding=(0, 0, 0)):
    """Drop-in replacement for F.conv3d; applies the rewrite only where it is faster."""
    if stride != 1 and stride != (1, 1, 1):
        return F.conv3d(x, weight, bias, stride, padding)
    if isinstance(padding, int):
        padding = (padding, padding, padding)
    # torch_npu's eager conv requires bias.dtype == input dtype, while the aclnn graph
    # path used by the model accepts a FLOAT bias on BF16 activations (that is what the
    # profile shows).  Neither arm can do what the other cannot, so hand that case
    # straight to F.conv3d and let it report the canonical error.
    if bias is not None and bias.dtype != x.dtype:
        return F.conv3d(x, weight, bias, stride, padding)
    fn = _decision(x, weight, tuple(padding))
    if fn is None:
        return F.conv3d(x, weight, bias, stride, padding)
    try:
        return fn(x, weight, bias=bias, padding=padding)
    except (ValueError, RuntimeError, IndexError):
        # Anything the rewrite cannot express must degrade to exactly what the caller
        # would have got without it, including the original error.
        return F.conv3d(x, weight, bias, stride, padding)
