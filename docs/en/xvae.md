<!-- Copyright 2026 The xLLM Authors. All Rights Reserved.
SPDX-License-Identifier: Apache-2.0 -->

# Packed XVAE operators

English | [简体中文](../zh/xvae.md)

The A3 build (`ascend910_93`, CANN 9.x) includes eight ACLNN operators in the
standard vendor package. Use the repository build and installer. There is no
separate decoder wheel. Install the matching xLLM bindings on all workers.

## Storage and tiling

For a single clip, expose NDC1HWC0 storage as a dense BF16
`[T, C/16, H, W, 16]` descriptor with the original address. The final projection
uses one block of 16 lanes with only 12 active channels. Index tables contain
byte offsets in INT32. The caller constructs them for the actual row width.
The device kernels read local dimensions from tiling data.

| ACLNN name | Contract |
| --- | --- |
| XvaeResidualHalo | Optionally add a residual, normalize and apply SiLU. Return a padded tile, residual sum when supplied, and two pairs of edge strips. Radius is one or two. |
| XvaeFillHalo | Fill the current frames' outer rim in place. Supply left/right strips and top/bottom strips including the corners. |
| XvaeMaskedNorm | Normalize with an optional FP32 spatial mask, activate and prepend two history planes. |
| XvaeConv | Apply a 3×3×3 convolution to 26, 10 or 3 planes (including two history planes) to produce 24, 8 or 1 respectively, using the packed FRACTAL_Z_3D weights and FP32 bias. Other batch lengths use the framework convolution. |
| XvaeResidualAdd | Add matching BF16 tiles into an existing output range. |
| XvaeRepeatRows | Double both spatial dimensions of a tile including the halo. |
| XvaePhaseAdd | Add a phase-ordered shortcut to the interior of a convolution result. The temporal factor is one or two. |
| XvaePackRgb | Interleave the four RGB subpixels into UINT8 `[T, 2H, 2W, 3]`. |

Both normalization operators take the last two physical planes of the prior
chunk as optional history. The first chunk receives zeros. Complete the halo
before using the padded output as a convolution input or saving its history.

For 241 frames on a 6×8 grid, the local sizes after the first spatial upsample
are 11/12×15 for 1920×1088, 7/8×10 for 1280×704 and 4/5×6 for 768×448.
The final RGB packing input is eight times as large along each spatial axis.
The framework owns frame batching and the choice of fallback.

Build the standard test extension in `test/python_test`, then run
`python3 -m pytest -q test_xvae_a3.py` there on A3.
