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
"""Tests for the conv3d_v2 operator migrated from cann/ops-nn.

conv3d_v2 is built as an ``aclnn_exclude`` custom operator in the
``custom_xllm_math`` vendor package (supporting Ascend910_93 and Ascend950).
On NPU it is reached through ``torch.nn.functional.conv3d``
(torch_npu -> aclnnConvolution -> custom Conv3DV2) once
``ASCEND_CUSTOM_OPP_PATH`` points at the installed vendor package.  No
pybind11 wrapper in ``custom_ops_lib`` is required.

Coverage (ported from the ops-nn conv3d_v2 test suite):
  * 27 production BF16 NCDHW shapes from the functional-acceptance suite,
    using deterministic pattern inputs and an analytic CPU sampled-point
    golden (identical to the ops-nn optimization campaign's harness).
  * Representative ST attribute combinations (fp16/bf16/fp32, stride, pad,
    dilation, groups, bias/no-bias, pointwise 1x1x1, k3x3x3), checked against
    a full CPU ``F.conv3d`` golden.

Run::

    export ASCEND_CUSTOM_OPP_PATH=<installed custom_xllm_math vendor>
    export LD_LIBRARY_PATH=$ASCEND_CUSTOM_OPP_PATH/op_api/lib:$LD_LIBRARY_PATH
    pytest -q test_conv3d_v2.py

The tests are skipped automatically when no NPU is available or when
``ASCEND_CUSTOM_OPP_PATH`` is unset, so that the built-in CANN convolution is
never mistaken for the migrated custom operator.
"""

import os

import pytest
import torch
import torch.nn.functional as F

torch_npu = pytest.importorskip("torch_npu")

PATTERN_LEN = 4096
PROD_ATOL = 0.05
PROD_RTOL = 0.01


# --------------------------------------------------------------------------- #
# Deterministic inputs (reproduce the ops-nn functional-acceptance harness)
# --------------------------------------------------------------------------- #
def host_pattern(kind: str) -> torch.Tensor:
    if kind == "input":
        return torch.linspace(-0.25, 0.25, PATTERN_LEN, dtype=torch.float32).to(torch.bfloat16)
    if kind == "weight":
        return torch.linspace(-0.125, 0.125, PATTERN_LEN, dtype=torch.float32).to(torch.bfloat16)
    if kind == "bias":
        return torch.linspace(-0.05, 0.05, PATTERN_LEN, dtype=torch.float32)
    raise ValueError(f"unknown pattern kind: {kind}")


def repeated_tensor(pattern: torch.Tensor, shape, device: torch.device) -> torch.Tensor:
    numel = 1
    for dim in shape:
        numel *= dim
    repeats = (numel + PATTERN_LEN - 1) // PATTERN_LEN
    return pattern.to(device).repeat(repeats)[:numel].reshape(shape).contiguous()


def make_inputs(dtype, input_shape, weight_shape, bias_shape, device):
    """Build deterministic NCDHW inputs with bias matching the input dtype.

    The Conv3DV2 backend signature uses FP32 bias; torch's public conv3d
    frontend requires bias dtype to match the input and emits the cast that
    feeds FP32 bias to the aclnn interface.  This mirrors the ops-nn harness.
    """
    if dtype == torch.bfloat16:
        p_in = host_pattern("input")
        p_w = host_pattern("weight")
        p_b = host_pattern("bias").to(torch.bfloat16)
    elif dtype == torch.float16:
        p_in = host_pattern("input").to(torch.float16)
        p_w = host_pattern("weight").to(torch.float16)
        p_b = host_pattern("bias").to(torch.float16)
    elif dtype == torch.float32:
        p_in = host_pattern("input").to(torch.float32)
        p_w = host_pattern("weight").to(torch.float32)
        p_b = host_pattern("bias").to(torch.float32)
    else:
        raise ValueError(f"unsupported dtype: {dtype}")

    x = repeated_tensor(p_in, input_shape, device)
    w = repeated_tensor(p_w, weight_shape, device)
    b = repeated_tensor(p_b, bias_shape, device) if bias_shape else None
    return x, w, b


def invoke_conv3d(x, w, b, stride, padding, dilation, groups):
    """Invoke Conv3DV2 on NPU through torch_npu's aclnnConvolution path."""
    return F.conv3d(
        x, w, b,
        stride=stride,
        padding=padding,
        dilation=dilation,
        groups=groups,
    )


# --------------------------------------------------------------------------- #
# CPU golden references
# --------------------------------------------------------------------------- #
def cpu_full_golden(x, w, b, stride, padding, dilation, groups):
    """Full-element CPU golden with float64 (fp32) / float32 (low precision) accumulation."""
    calc_dtype = torch.float64 if x.dtype == torch.float32 else torch.float32
    xc = x.detach().cpu().to(calc_dtype)
    wc = w.detach().cpu().to(calc_dtype)
    bc = b.detach().cpu().to(calc_dtype) if b is not None else None
    out = F.conv3d(xc, wc, bc, stride=stride, padding=padding, dilation=dilation, groups=groups)
    return out.to(x.dtype)


def cpu_sampled_golden(case, output):
    """Analytic CPU golden at a few output coordinates (no full CPU conv3d).

    Matches the ops-nn functional-acceptance harness: computes the exact
    bf16 rounded dot product for 5 coordinates using the deterministic
    pattern, so large production shapes can be verified without materializing
    a multi-GB CPU reference tensor.
    """
    import numpy as np

    _, c_in, d_in, h_in, w_in = case["input_shape"]
    c_out, _, kd, kh, kw = case["weight_shape"]
    _, _, d_out, h_out, w_out = case["output_shape"]
    stride_d, stride_h, stride_w = case["strides"]
    dilation_d, dilation_h, dilation_w = case["dilations"]
    pads = case["pads"]
    if len(pads) == 3:
        pd_front = pd_back = pads[0]
        ph_front = ph_back = pads[1]
        pw_front = pw_back = pads[2]
    elif len(pads) == 6:
        pd_front, pd_back, ph_front, ph_back, pw_front, pw_back = pads
    else:
        raise ValueError(f"unsupported pads length: {len(pads)}")

    input_pattern = host_pattern("input").float().numpy()
    weight_pattern = host_pattern("weight").float().numpy()
    bias_pattern = host_pattern("bias").to(torch.bfloat16).float().numpy()

    coordinates = [
        (0, 0, 0, 0),
        (c_out - 1, d_out - 1, h_out - 1, w_out - 1),
        (c_out // 2, d_out // 2, h_out // 2, w_out // 2),
        (0, 0, h_out - 1, w_out - 1),
        (c_out - 1, d_out - 1, 0, 0),
    ]
    kd_grid, kh_grid, kw_grid = np.meshgrid(
        np.arange(kd, dtype=np.int64),
        np.arange(kh, dtype=np.int64),
        np.arange(kw, dtype=np.int64),
        indexing="ij",
    )
    kd_flat, kh_flat, kw_flat = kd_grid.reshape(-1), kh_grid.reshape(-1), kw_grid.reshape(-1)
    k_volume = kd * kh * kw

    checks = []
    for co, od, oh, ow in coordinates:
        id_values = od * stride_d - pd_front + kd_flat * dilation_d
        ih_values = oh * stride_h - ph_front + kh_flat * dilation_h
        iw_values = ow * stride_w - pw_front + kw_flat * dilation_w
        ci = np.arange(c_in, dtype=np.int64)[:, None]
        id_grid = np.broadcast_to(id_values[None, :], (c_in, k_volume))
        ih_grid = np.broadcast_to(ih_values[None, :], (c_in, k_volume))
        iw_grid = np.broadcast_to(iw_values[None, :], (c_in, k_volume))
        valid = (
            (id_grid >= 0) & (id_grid < d_in)
            & (ih_grid >= 0) & (ih_grid < h_in)
            & (iw_grid >= 0) & (iw_grid < w_in)
        )
        ci_grid = np.broadcast_to(ci, id_grid.shape)
        input_indices = (((ci_grid * d_in + id_grid) * h_in + ih_grid) * w_in + iw_grid)
        k_indices = np.broadcast_to(np.arange(k_volume, dtype=np.int64)[None, :], id_grid.shape)
        weight_indices = (co * c_in + ci_grid) * k_volume + k_indices
        products = (
            input_pattern[input_indices[valid] % PATTERN_LEN]
            * weight_pattern[weight_indices[valid] % PATTERN_LEN]
        )
        value = np.sum(products, dtype=np.float32) + bias_pattern[co % PATTERN_LEN]
        expected = float(torch.tensor(value, dtype=torch.float32).to(torch.bfloat16).float().item())
        actual = float(output[0, co, od, oh, ow].detach().float().item())
        abs_error = abs(actual - expected)
        tolerance = case["atol"] + case["rtol"] * abs(expected)
        checks.append({
            "coordinate": [0, co, od, oh, ow],
            "expected": expected,
            "actual": actual,
            "abs_error": abs_error,
            "tolerance": tolerance,
            "pass": bool(np.isfinite(actual) and abs_error <= tolerance),
        })
    return checks


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #
@pytest.fixture
def npu_device():
    try:
        device_id = int(os.getenv("NPU_DEVICE_ID", os.getenv("ASCEND_DEVICE_ID", "0")))
        torch_npu.npu.set_device(device_id)
    except Exception as exc:
        pytest.skip(f"NPU device not available: {exc}")
    if not os.environ.get("ASCEND_CUSTOM_OPP_PATH"):
        pytest.skip(
            "ASCEND_CUSTOM_OPP_PATH is not set; point it to the installed "
            "custom_xllm_math vendor to exercise the migrated Conv3DV2 operator"
        )
    return torch.device(f"npu:{device_id}")


def _validate_cmp(y_cal, y_ref, atol, rtol):
    assert y_cal.shape == y_ref.shape, f"shape mismatch: {y_cal.shape} != {y_ref.shape}"
    assert torch.isfinite(y_cal).all(), "output contains non-finite values"
    torch.testing.assert_close(y_cal, y_ref, atol=atol, rtol=rtol, equal_nan=False)


# --------------------------------------------------------------------------- #
# 27 production BF16 NCDHW shapes (functional-acceptance suite)
#   (case_id, input_shape, weight_shape, output_shape,
#    strides, pads, dilations, groups)
#   pads/strides/dilations are (D, H, W) symmetric per side.
# --------------------------------------------------------------------------- #
PRODUCTION_CASES = [
    ("c3dv2_k3x3x3_c160_d128_h146_w242_co160", (1, 160, 128, 146, 242), (160, 160, 3, 3, 3), (1, 160, 130, 146, 242), (1, 1, 1), (2, 1, 1), (1, 1, 1), 1),
    ("c3dv2_k3x3x3_c160_d139_h146_w242_co160", (1, 160, 139, 146, 242), (160, 160, 3, 3, 3), (1, 160, 141, 146, 242), (1, 1, 1), (2, 1, 1), (1, 1, 1), 1),
    ("c3dv2_k3x3x3_c320_d128_h74_w122_co320", (1, 320, 128, 74, 122), (320, 320, 3, 3, 3), (1, 320, 130, 74, 122), (1, 1, 1), (2, 1, 1), (1, 1, 1), 1),
    ("c3dv2_k3x3x3_c640_d121_h38_w62_co640", (1, 640, 121, 38, 62), (640, 640, 3, 3, 3), (1, 640, 123, 38, 62), (1, 1, 1), (2, 1, 1), (1, 1, 1), 1),
    ("c3dv2_k3x3x3_c320_d139_h74_w122_co320", (1, 320, 139, 74, 122), (320, 320, 3, 3, 3), (1, 320, 141, 74, 122), (1, 1, 1), (2, 1, 1), (1, 1, 1), 1),
    ("c3dv2_k3x3x3_c1280_d61_h20_w32_co1280", (1, 1280, 61, 20, 32), (1280, 1280, 3, 3, 3), (1, 1280, 63, 20, 32), (1, 1, 1), (2, 1, 1), (1, 1, 1), 1),
    ("c3dv2_k3x3x3_c1280_d61_h11_w17_co1280", (1, 1280, 61, 11, 17), (1280, 1280, 3, 3, 3), (1, 1280, 63, 11, 17), (1, 1, 1), (2, 1, 1), (1, 1, 1), 1),
    ("c3dv2_k1x3x3_c640_d36_h74_w122_co320", (1, 640, 36, 74, 122), (320, 640, 1, 3, 3), (1, 320, 36, 74, 122), (1, 1, 1), (0, 1, 1), (1, 1, 1), 1),
    ("c3dv2_k1x3x3_c320_d8_h146_w242_co160", (1, 320, 8, 146, 242), (160, 320, 1, 3, 3), (1, 160, 8, 146, 242), (1, 1, 1), (0, 1, 1), (1, 1, 1), 1),
    ("c3dv2_k1x3x3_c1280_d36_h38_w62_co640", (1, 1280, 36, 38, 62), (640, 1280, 1, 3, 3), (1, 640, 36, 38, 62), (1, 1, 1), (0, 1, 1), (1, 1, 1), 1),
    ("c3dv2_k3x3x3_c160_d139_h146_w242_co16", (1, 160, 139, 146, 242), (16, 160, 3, 3, 3), (1, 16, 141, 146, 242), (1, 1, 1), (2, 1, 1), (1, 1, 1), 1),
    ("c3dv2_k3x3x3_c160_d128_h146_w242_co16", (1, 160, 128, 146, 242), (16, 160, 3, 3, 3), (1, 16, 130, 146, 242), (1, 1, 1), (2, 1, 1), (1, 1, 1), 1),
    ("c3dv2_k3x1x1_c640_d18_h36_w60_co1280", (1, 640, 18, 36, 60), (1280, 640, 3, 1, 1), (1, 1280, 20, 36, 60), (1, 1, 1), (2, 0, 0), (1, 1, 1), 1),
    ("c3dv2_k1x3x3_c1280_d31_h38_w62_co640", (1, 1280, 31, 38, 62), (640, 1280, 1, 3, 3), (1, 640, 31, 38, 62), (1, 1, 1), (0, 1, 1), (1, 1, 1), 1),
    ("c3dv2_k1x3x3_c1280_d30_h38_w62_co640", (1, 1280, 30, 38, 62), (640, 1280, 1, 3, 3), (1, 640, 30, 38, 62), (1, 1, 1), (0, 1, 1), (1, 1, 1), 1),
    ("c3dv2_k1x3x3_c640_d31_h74_w122_co320", (1, 640, 31, 74, 122), (320, 640, 1, 3, 3), (1, 320, 31, 74, 122), (1, 1, 1), (0, 1, 1), (1, 1, 1), 1),
    ("c3dv2_k1x3x3_c1280_d8_h20_w32_co1280", (1, 1280, 8, 20, 32), (1280, 1280, 1, 3, 3), (1, 1280, 8, 20, 32), (1, 1, 1), (0, 1, 1), (1, 1, 1), 1),
    ("c3dv2_k1x3x3_c640_d22_h74_w122_co320", (1, 640, 22, 74, 122), (320, 640, 1, 3, 3), (1, 320, 22, 74, 122), (1, 1, 1), (0, 1, 1), (1, 1, 1), 1),
    ("c3dv2_k3x1x1_c1280_d18_h18_w30_co2560", (1, 1280, 18, 18, 30), (2560, 1280, 3, 1, 1), (1, 2560, 20, 18, 30), (1, 1, 1), (2, 0, 0), (1, 1, 1), 1),
    ("c3dv2_k1x1x1_c1280_d61_h9_w15_co1280", (1, 1280, 61, 9, 15), (1280, 1280, 1, 1, 1), (1, 1280, 61, 9, 15), (1, 1, 1), (0, 0, 0), (1, 1, 1), 1),
    ("c3dv2_k3x1x1_c640_d16_h36_w60_co1280", (1, 640, 16, 36, 60), (1280, 640, 3, 1, 1), (1, 1280, 18, 36, 60), (1, 1, 1), (2, 0, 0), (1, 1, 1), 1),
    ("c3dv2_k3x1x1_c640_d11_h36_w60_co1280", (1, 640, 11, 36, 60), (1280, 640, 3, 1, 1), (1, 1280, 13, 36, 60), (1, 1, 1), (2, 0, 0), (1, 1, 1), 1),
    ("c3dv2_k3x1x1_c1280_d15_h18_w30_co2560", (1, 1280, 15, 18, 30), (2560, 1280, 3, 1, 1), (1, 2560, 17, 18, 30), (1, 1, 1), (2, 0, 0), (1, 1, 1), 1),
    ("c3dv2_k3x1x1_c1280_d16_h18_w30_co2560", (1, 1280, 16, 18, 30), (2560, 1280, 3, 1, 1), (1, 2560, 18, 18, 30), (1, 1, 1), (2, 0, 0), (1, 1, 1), 1),
    ("c3dv2_k1x3x3_c320_d3_h146_w242_co160", (1, 320, 3, 146, 242), (160, 320, 1, 3, 3), (1, 160, 3, 146, 242), (1, 1, 1), (0, 1, 1), (1, 1, 1), 1),
    ("c3dv2_k3x3x3_c128_d61_h11_w17_co1280", (1, 128, 61, 11, 17), (1280, 128, 3, 3, 3), (1, 1280, 63, 11, 17), (1, 1, 1), (2, 1, 1), (1, 1, 1), 1),
    ("c3dv2_k1x3x3_c1280_d5_h20_w32_co1280", (1, 1280, 5, 20, 32), (1280, 1280, 1, 3, 3), (1, 1280, 5, 20, 32), (1, 1, 1), (0, 1, 1), (1, 1, 1), 1),
]


@pytest.mark.parametrize(
    "case_tuple", PRODUCTION_CASES, ids=[c[0] for c in PRODUCTION_CASES]
)
def test_conv3d_v2_production_shapes(npu_device, case_tuple):
    """Production BF16 NCDHW case: shape/dtype + analytic CPU sampled-point golden."""
    (case_id, in_shape, w_shape, out_shape, strides, pads, dilations, groups) = case_tuple
    case = {
        "case_id": case_id,
        "input_shape": in_shape,
        "weight_shape": w_shape,
        "output_shape": out_shape,
        "strides": strides,
        "pads": pads,
        "dilations": dilations,
        "groups": groups,
        "atol": PROD_ATOL,
        "rtol": PROD_RTOL,
    }
    x, w, b = make_inputs(torch.bfloat16, in_shape, w_shape, (w_shape[0],), npu_device)
    out = invoke_conv3d(x, w, b, stride=strides, padding=pads, dilation=dilations, groups=groups)
    torch_npu.npu.synchronize()

    assert tuple(out.shape) == out_shape, f"output shape mismatch: {tuple(out.shape)} != {out_shape}"
    assert out.dtype == torch.bfloat16, f"unexpected output dtype: {out.dtype}"
    assert torch.isfinite(out).all(), "output contains non-finite values"

    checks = cpu_sampled_golden(case, out)
    failures = [c for c in checks if not c["pass"]]
    assert not failures, f"{case_id} sampled golden mismatches: {failures}"


# --------------------------------------------------------------------------- #
# ST attribute combinations (ported from ops-nn tests/st/arch35/ttk_kernel_conv3d.csv)
#   Only NCDHW / non-quantized cases expressible via torch F.conv3d are included;
#   NDHWC/DHWCN/FRACTAL_Z_3D/int8/hifloat8 kernel-format cases require TTK
#   data layouts and are covered by the ops-nn ST suite.
# --------------------------------------------------------------------------- #
ST_CASES = [
    # (name, dtype, input_shape, weight_shape, bias_shape, stride, pad, dilation, groups, atol, rtol)
    ("fp16_k3x3x3_pad1_bias", torch.float16, (4, 256, 3, 4, 14), (64, 256, 3, 3, 3), (64,), (1, 1, 1), (1, 1, 1), (1, 1, 1), 1, 0.05, 0.01),
    ("bf16_k3x3x3_pad1_bias", torch.bfloat16, (4, 256, 3, 4, 14), (64, 256, 3, 3, 3), (64,), (1, 1, 1), (1, 1, 1), (1, 1, 1), 1, 0.05, 0.01),
    ("fp16_k3x3x3_stride2_no_bias", torch.float16, (2, 16, 5, 8, 8), (32, 16, 3, 3, 3), None, (2, 2, 2), (1, 1, 1), (1, 1, 1), 1, 0.05, 0.01),
    ("bf16_k3x3x3_pad1_bias_small", torch.bfloat16, (4, 8, 6, 16, 16), (16, 8, 3, 3, 3), (16,), (1, 1, 1), (1, 1, 1), (1, 1, 1), 1, 0.05, 0.01),
    ("fp32_k1x1x1_nopad_bias", torch.float32, (4, 3, 5, 5, 5), (6, 3, 1, 1, 1), (6,), (1, 1, 1), (0, 0, 0), (1, 1, 1), 1, 1e-3, 1e-3),
    ("fp16_k1x1x1_pointwise_no_bias", torch.float16, (2, 64, 4, 8, 8), (128, 64, 1, 1, 1), None, (1, 1, 1), (0, 0, 0), (1, 1, 1), 1, 0.05, 0.01),
    ("fp16_k3x3x3_dilation_hw_no_bias", torch.float16, (1, 8, 8, 16, 16), (16, 8, 3, 3, 3), None, (1, 1, 1), (0, 0, 0), (1, 2, 2), 1, 0.05, 0.01),
    ("fp32_k3x3x3_groups2_stride_d", torch.float32, (1, 4, 8, 8, 8), (16, 2, 3, 3, 3), (16,), (2, 1, 1), (1, 1, 1), (2, 2, 1), 2, 1e-3, 1e-3),
]


@pytest.mark.parametrize(
    "st_case", ST_CASES, ids=[c[0] for c in ST_CASES]
)
def test_conv3d_v2_st_attributes(npu_device, st_case):
    """ST attribute combination: full CPU F.conv3d golden comparison."""
    (_, dtype, in_shape, w_shape, b_shape, stride, pad, dilation, groups, atol, rtol) = st_case
    x, w, b = make_inputs(dtype, in_shape, w_shape, b_shape, npu_device)
    out = invoke_conv3d(x, w, b, stride=stride, padding=pad, dilation=dilation, groups=groups)
    torch_npu.npu.synchronize()

    ref = cpu_full_golden(x, w, b, stride=stride, padding=pad, dilation=dilation, groups=groups)
    _validate_cmp(out.detach().cpu(), ref, atol=atol, rtol=rtol)
