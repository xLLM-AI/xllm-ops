# Packed video decoder kernels for Ascend A3

A full `bash build.sh` for `ascend910_93` on AArch64 builds this PyTorch
extension and installs both libraries next to each other in the active
Python environment. Filtered ACLNN builds and other targets skip it.
To build the decoder alone, run the commands below from the repository root.
The supported configuration is Linux AArch64, CANN 9.0.0 (dav-2201),
PyTorch 2.9 and torch_npu 2.9. Source the CANN environment and activate the
matching Python environment before configuring.

```bash
cmake -S xllm_ops/xvae_a3 -B build/xllm_ops/xvae_a3 -DCMAKE_BUILD_TYPE=Release \
    -DPython3_EXECUTABLE="$(command -v python)"
cmake --build build/xllm_ops/xvae_a3 -j 6
cmake --install build/xllm_ops/xvae_a3 --prefix "$PWD/build/xvae_modules"
export PYTHONPATH="$PWD/build/xvae_modules:${PYTHONPATH:-}"
python -m pytest -q test/python_test/test_xvae_a3.py
```

Keep the Python extension and the device library in the same directory.
The device library uses the Ascend linker for kernel registration. Tiling is
computed from the installed CANN headers and platform API. No offline
tiling files, model weights or prebuilt libraries are required.

Use the same build on every rank. Check `supports_tile(h, w)` for every
tile after balancing the first spatial upsample (68×120). Height is a
runtime stride from 8 to 34. Width is 30 or 15 because the halo and RGB
kernels specialize on the row width. For example, 2×4 gives 34×30,
4×4 gives 17×30, 4×8 gives 17×15, 6×8 gives 12×15 or 11×15, and
8×8 gives 9×15 or 8×15. The caller decides the communication groups
and selects the framework decoder for unsupported devices or shapes.
Conv3D descriptors are cached by channel count and padded dimensions.

## Caller contract

These low-level out-parameter operations run on the current NPU stream.
Callers own the tensors, stream dependencies and communication. Use
non-overlapping, contiguous buffers on one device. The logical video shape
is [1,C,T,H,W] with NDC1HWC0 storage. Raw planes use [T,C/16,H,W,16].
Offsets in copy_planes and residual_add count BF16 elements. Index tables
for on-chip gathers contain int32 byte offsets.

| Entry | Contract |
|---|---|
| residual_halo, fill_halo | Prepare residual, RMS normalization and SiLU, write separate edge strips, then fill exchanged edges. For a base tile h×w, use 640×2h×2w, 320×4h×4w or 160×8h×8w. Retain two history planes. |
| masked_norm | Normalize and activate the second convolution input. A float mask zeros padding outside the full image. |
| conv24 | Valid 3×3×3 convolution. Use 26 input frames including history, 24 output frames, FRACTAL_Z_3D weights and FP32 bias. Supports 160 and 320 channels. |
| repeat_rows, phase_add | Spatial 2× expansion and phase-ordered shortcut addition. Input widths are w, 2w and 4w. |
| pack_rgb | Convert 12 logical channels in a padded 16-lane tile to interleaved uint8 RGB. Output is [T,16h,16w,3]. |
| copy_planes, residual_add | Move consecutive time planes or add packed activations directly into a larger time range. |

Scope these operators to the supported geometry and validate generated index
tables before use. Retain a framework path for other layouts or devices.
