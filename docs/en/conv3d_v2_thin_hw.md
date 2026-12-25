# Thin-Spatial Conv3D Rewrite for Ascend910_93

## Problem

On Ascend910_93 (A3) the Conv3DV2 matmul derives its M axis from a single output
frame, i.e. `M = ho * wo`. Video-VAE latents are the opposite of the image case
this assumes: the temporal axis is long while each frame is tiny. For the JoyOV2
shape `1x1280x61x6x7, kernel 3x3x3, pad (2,0,0) -> 1x1280x63x4x5`, the output
frame is only `4*5 = 20` pixels, so the basic block is capped at `mAL1 = 32` and
`nBL1 = 32`, giving 32x32 MMA tiles.

Measured tiling on device:

```
singleCoreM=20  mAL1=32  nBL1=32  kAL1=34560  kBL1=1440
iterateMNOrder=1(N_FST)  blockDim=24  ->  ~42 TFLOP/s
```

The same operator reaches ~290 TFLOP/s once `mAL1/nBL1` are 256. Sweeping the
`abL1Mode` space does not help: the default is already the fastest of the four,
and the two modes that raise `nBL1` to 160 fail at run time (`507015`) because a
full-K weight tile would need about 11 MB of L1.

## Fix

Fold the temporal (and optionally the vertical) taps into the input channel
axis. The remaining kernel no longer spans rows, so the output `(d, h)` axes can
be merged into one row axis and `M` grows to `Do * H * Wo` (1890 instead of 20).
`K` stays `Cin * kd * kh * kw`, so the FLOP count is preserved apart from the
`H / Ho` row overlap.

For `kd == 1` there is nothing to fold and no copy at all: NCDHW stores D and H
adjacently, so merging them is a pure view.

Guard rows are not required. Frame `f` owns rows `[f*H, f*H+H-1]`; its `Ho`
useful outputs start at `f*H + i` with `i < Ho`, and the window ends at
`f*H + Ho + kh - 2 = f*H + H - 1`, which is still inside the frame.

## Measured result (host102, Ascend910_9382, BF16)

26 profile shapes, fp32 equivalence checked before timing, interleaved rounds:

```
baseline total            89.3 ms
saved by conv3d_auto      16.0 ms (18.0%)
correctness failures      0 / 26

conv_1280_61_6_7_1280_3_3_3_2_0_0   2633.9 -> 1074.3 us  -59.2%  (10 calls, +15.6 ms)
conv_1280_61_4_5_1280_1_1_1         261.1  ->   92.5 us  -64.6%  (4 calls, +0.67 ms)
conv_128_61_6_7_1280_3_3_3_2_0_0    331.7  ->  255.3 us  -23.0%
23 non-gated shapes                          within noise (they keep F.conv3d)
```

Peak memory grows by about 40 MB per rewritten call (the folded input plus a
transient copy) against roughly 13 GB of headroom on this workload.

## Usage and limits

```python
from conv3d_thin_hw import conv3d_auto
y = conv3d_auto(x, weight, bias=None, stride=1, padding=(2, 0, 0))
```

The gate is: `ho * wo <= 32`, `Cin >= 128`, merged row count
`do * ho * wo >= 512`, and no spatial padding. A separate zero-copy view path
handles `kd == kh == kw == 1`. Shapes outside the gate measured slower with the
rewrite (`ho*wo = 80` by 13%, `320` by 40%), and for short clips the rearrange
cost dominates outright (a `Cin=128, D=21` case loses 1.9x), so the gate is load
bearing rather than cosmetic. Only stride 1 is supported; anything with spatial
padding falls back to `F.conv3d`.

BF16 output is not bit-exact because the reduction order changes; fp32 agreement
is about `3e-7`. End-to-end quality validation in the consuming model is still
required before enabling this by default.

Tests: `test/python_test/test_conv3d_thin_hw.py` (CPU float32 equivalence, gate
behaviour, optional NPU speed check).
