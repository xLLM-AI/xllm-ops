# Packed video decoder kernels for Ascend A3

A full `bash build.sh` for `ascend910_93` on AArch64 builds this PyTorch
extension and installs both libraries next to each other in the active
Python environment. Filtered ACLNN builds and other targets skip it.
To build the decoder alone, run the commands below from the repository root.
The supported configuration is Linux AArch64, CANN 9.0.0 (dav-2201),
PyTorch 2.9 and torch_npu 2.9. Source the CANN environment and activate the
matching Python environment before configuring.

```bash
cmake -S experimental/xvae_a3 -B build/xvae_a3 -DCMAKE_BUILD_TYPE=Release \
    -DPython3_EXECUTABLE="$(command -v python)"
cmake --build build/xvae_a3 -j 6
cmake --install build/xvae_a3 --prefix "$PWD/build/xvae_modules"
export PYTHONPATH="$PWD/build/xvae_modules:${PYTHONPATH:-}"
python -m pytest -q experimental/xvae_a3/test_xvae_a3.py
```

Keep the Python extension and the device library in the same directory.
The device library uses the Ascend linker for kernel registration. Tiling is
computed from the installed CANN headers and platform API. No offline
tiling files, model weights or prebuilt libraries are required.

Use the same build on every rank. The 4×4, 4×8 and 6×8 grids use
16, 32 and 48 ranks respectively. The caller exchanges spatial stripes.
For 6×8, require `xllm_xvae_a3.supports_multihost_rows`. The 68 rows
after the first upsample split as 12, 12, 11, 11, 11, 11. The six
tile rows retain these proportions as height doubles at each stage.

## Caller contract

These low-level out-parameter operations run on the current NPU stream.
Callers own the tensors, stream dependencies and communication. Use
non-overlapping, contiguous buffers on one device. The logical video shape
is [1,C,T,H,W] with NDC1HWC0 storage. Raw planes use [T,C/16,H,W,16].
Offsets in copy_planes and residual_add count BF16 elements. Index tables
for on-chip gathers contain int32 byte offsets.

| Entry | Contract |
|---|---|
| residual_halo, fill_halo | Prepare residual, RMS normalization and SiLU, write separate edge strips, then fill exchanged edges. Tiles are 640×34×60, 320×68×120 or 160×136×240 on 4×4, and 640×34×30, 320×68×60 or 160×136×120 on 4×8. On 6×8 the corresponding heights are 24/22, 48/44 and 96/88. Retain two history planes. |
| masked_norm | Normalize and activate the second convolution input. A float mask zeros padding outside the full image. |
| conv24 | Valid 3×3×3 convolution. Use 26 input frames including history, 24 output frames, FRACTAL_Z_3D weights and FP32 bias. Supports 160 and 320 channels. |
| repeat_rows, phase_add | Spatial 2× expansion and phase-ordered shortcut addition. Supported widths before expansion are 30, 60 and 120 on 4×4, and 15, 30 and 60 on 4×8. |
| pack_rgb | Convert 12 logical channels in a padded 16-lane tile to interleaved uint8 RGB. Output is [T,272,480,3] on 4×4 or [T,272,240,3] on 4×8. For 6×8 the RGB tile height is 192 or 176 with width 240. |
| copy_planes, residual_add | Move consecutive time planes or add packed activations directly into a larger time range. |

Scope these operators to the supported geometry and validate generated index
tables before use. Retain a framework path for other layouts or devices.
