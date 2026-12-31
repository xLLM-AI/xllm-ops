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

`kh == 1` is the other free case: `Ho == H`, so stacking frames onto the row axis
adds no FLOPs and only pays for the copy. That is worth it as long as the plain M
is still under the 256-row MMA block and nothing has to be padded.

Guard rows are not required. Frame `f` owns rows `[f*H, f*H+H-1]`; its `Ho`
useful outputs start at `f*H + i` with `i < Ho`, and the window ends at
`f*H + Ho + kh - 2 = f*H + H - 1`, which is still inside the frame.

## What the rearrangement actually costs

Component-wise measurement of the rewritten call on shape 1 (BF16, same process,
device under moderate load so the shares are what matter):

| component | us | note |
|---|---|---|
| `F.pad(x, D)` | 65.7 | 7.0 MB written, ~107 GB/s |
| `unfold` + `permute` | 10.7 | view only |
| `contiguous` | 58.8 | the real rearrange, 20.3 MB |
| `F.pad` for the `kh-1` tail rows | 138.0 | copies the whole folded tensor again |
| conv on the folded layout | 1188.3 | the kernel itself |
| output slice | 17.3 | |

So the input side costs 290.5 us, i.e. 18.7% of the rewritten call: the rewrite
still lands at 2.01x against the plain conv, but the kernel alone would have
delivered 2.58x. Only 58.8 us of that overhead is the rearrange; the rest is two
`F.pad` calls that move data for nothing. Any eager op here carries a ~35-65 us
floor regardless of size, so dropping ops matters as much as dropping bytes.

`fold_kd_only` therefore reserves the `kh-1` trailing rows when allocating the
folded buffer and fills it with a single `copy_`, instead of materialising the
folded tensor and padding it afterwards. That measured 1715.7 -> 1490.5 us against
the previous version at the same load. For `kh == 1` there is no tail to reserve
and the plain `contiguous()` path is kept, which is a few percent faster there.

Two alternatives were tried and rejected on measurement: writing each temporal tap
with a strided channel copy (no input pad at all) came out 20% slower, and
splitting the conv into `kd` calls over pure views (zero input copy, same FLOPs)
came out 40% slower, because three launches plus the accumulate cost more than one
rearrange.

## Measured result (host102, Ascend910_9382, BF16)

Acceptance run over the 26 profile shapes, using the file exactly as committed
(fp32 equivalence checked per shape before timing, arms interleaved round by round,
11 rounds, device load 54-56):

```
baseline total (median)              117.6 ms
saved by conv3d_auto (gated shapes)   17.2 ms (14.6%)
correctness failures                   0 / 26

conv_1280_61_6_7_1280_3_3_3_2_0_0   3083.5 -> 1440.0 us  -53.3%  (10 calls, +16.4 ms)
conv_1280_61_4_5_1280_1_1_1_0_0_0    335.1 ->  179.5 us  -46.4%  (4 calls, +0.62 ms, bit-exact)
conv_1280_14_8_10_2560_3_1_1_0_0_0   513.4 ->  288.6 us  -43.8%  (temporal gate)
conv_1280_26_8_10_2560_3_1_1_0_0_0   642.6 ->  410.3 us  -36.2%  (temporal gate)
conv_128_61_6_7_1280_3_3_3_2_0_0     449.7 ->  405.9 us   -9.7%  (within noise)
21 non-gated shapes                          bit-identical output, same code path
```

The 21 non-gated shapes run literally the same code in both arms, so their spread is
the resolution of the table: median 2.1%, p90 5.6%, worst 9.0%. Deltas below ~5% on
a single shape are not measurements; the min-of-rounds column lands within 2 points of
the median on every gated shape.

An earlier quiet-window run (load 24) on the previous version of the fold:

```
baseline total            89.3 ms
saved by conv3d_auto      16.0 ms (18.0%)
correctness failures      0 / 26

conv_1280_61_6_7_1280_3_3_3_2_0_0   2633.9 -> 1074.3 us  -59.2%  (10 calls, +15.6 ms)
conv_1280_61_4_5_1280_1_1_1         261.1  ->   92.5 us  -64.6%  (4 calls, +0.67 ms)
conv_128_61_6_7_1280_3_3_3_2_0_0    331.7  ->  255.3 us  -23.0%
23 non-gated shapes                          within noise (they keep F.conv3d)
```

Absolute numbers track device load, so the two blocks are not comparable to each other;
the same-process comparison below is the one that isolates the change.

The same-process comparison between the previous fold and the single-pass fold,
which is the number to trust for the incremental change (BF16, 13 interleaved
rounds, load 57-60):

```
shape                        plain    fold(old)   fold(new)   new vs plain
conv_1280_61_6_7_...         2983.7    1715.7       1490.5      -50.0%
conv_1280_61_5_7_...         2965.0    1591.8       1425.4      -51.9%
conv_128_61_6_7_...           397.0     412.9        374.7       -5.6%
conv_1280_26_8_10_2560        673.4     414.5        444.7      -34.0%  (kh==1 keeps the old path)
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
padding falls back to `F.conv3d`. A bias must have the same dtype as the input:
eager `F.conv3d` rejects bf16 activations with a fp32 bias, which is the combination
the profiled graph uses (its Conv3DV2 inputs are `DT_BF16;DT_BF16;FLOAT`, and a
`Cast` builds that bias per call). `conv3d_auto` hands a dtype-mismatched bias
straight to `F.conv3d` so callers see the canonical error, and falls back on any
other failure inside a rewrite as well.

The temporal gate (`is_beneficial_temporal`) additionally accepts `kd >= 2` with
`kh == 1` when `ho * wo < 256` and padding is zero on all three axes: measured
`-38.3%` and `-46.6%` on the two `(3,1,1)` shapes with `ho * wo = 80`, while the
same shape with `pad_d = 2` is `+1.6%` and `ho * wo = 320` is `+34.9%`.

The rewrite decision is cached per `(shape, dtype, padding)` because the gate
arithmetic itself costs roughly 14 us per call on this device.

BF16 output is not bit-exact where a fold happens, because the reduction order
changes; fp32 agreement is about `3e-7`. The `kd == 1` view path is the exception:
it measured **bit-identical** output to `F.conv3d` while still being 55.7% faster,
so that branch carries no numerical risk. End-to-end quality validation in the
consuming model is still required for the folding branches before enabling this by
default.

Tests: `test/python_test/test_conv3d_thin_hw.py` (CPU float32 equivalence, gate
behaviour, optional NPU speed check).
