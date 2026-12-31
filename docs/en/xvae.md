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

## Dense tiles on Ascend 950PR

The standard `ascend950` build on CANN 9.1 includes four ACLNN operators for
contiguous BF16 `[1,C,T,H,W]` tiles. Deploy the same package on all ranks.
The validated schedule uses one host, a 2×4 grid and 241 frames at
1920×1088. The model uses the generic path at 1280×704 and 768×448.
The eight A3 operators retain their packed layouts. Both chips share the
`XvaeConv` and `XvaePackRgb` interfaces. Host tiling reads the SoC type.
The build selects the kernel implementation for the target architecture.

| ACLNN name | Contract |
| --- | --- |
| XvaeConv | Valid 3×3×3 convolution with BF16 bias and weights packed as `[3,C/16,3,3,C/16,16,16]`. The head handles 62→60 frames at 640 or 1280 channels. The tail handles 10→8 and 3→1 at 160 or 320 channels. Query `aclnnXvaeConvSupportsDense` before packing. |
| XvaeJoinHistory | Prepend two contiguous history planes and optionally add two top and bottom rows after the caller exchanges width halos. |
| XvaeRmsNormSilu | Reduce 160 or 320 channels in FP32, round the scaled RMSNorm output to BF16 and apply SiLU. |
| XvaePackRgb | Use INT32 byte offsets to rearrange and quantize twelve 272×240 planes into UINT8 `[T,544,480,3]`. |

The convolution uses the CANN 9.1 arch35 Conv3DV2 headers and checks the
528-byte tiling descriptor at compile time. Run
`bash build.sh --compute-unit=ascend950` at the repository root. Build the
test extension under `test/python_test` and run
`python3 -m pytest -q test_xvae_a5.py` there. Convolution and activation use
absolute and relative tolerances of 0.015625. History and RGB must match exactly.
