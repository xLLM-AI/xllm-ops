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
"""CPU float64 golden vs NPU tests for the FusedGatedInjectGroupRmsNorm op.

Semantics (identical to the taskbook golden.py, the only accuracy baseline):

    combined     = residual + gate * output                 # gate per stream
    mean_sq      = mean(combined^2, group dim, keepdim)     # per stream
    normed       = combined * rsqrt(mean_sq + epsilon) *
                   (weight + 1 when add_gamma_offset else weight)
    residual_out = combined

Shapes: residual [..., S*G], output [..., G], gate [..., S],
weight [S*G]; both outputs keep residual's shape and dtype.

Accuracy gate (taskbook mixed tolerance): elementwise
abs(actual - golden) <= atol + rtol * abs(golden),
matched_ratio >= 0.99 and max_abs_error <= max(table constant, 32 * ULP):
    bfloat16 rtol = atol = 2^-7,  max_abs_error constant 1e-1
    float16  rtol = atol = 2^-8,  max_abs_error constant 5e-2
    float32  rtol = atol = 2^-13, max_abs_error constant 1e-2

Coverage: three dtypes, num_streams in {1, 2, 4, 8}, group_size in
{64, 195, 2560, 3072, 3584, 4096, 5120, 8192}, token counts
{1, 3, 4, 6, 17, 24, 256, 1024}, rank-2 and rank-3 inputs, both
add_gamma_offset modes, epsilon 1e-6/1e-5, near-zero residuals, empty
tensors, non-contiguous inputs and rejected invalid parameters.
"""

import math

import pytest
import torch


torch_npu = pytest.importorskip("torch_npu")
custom_ops = pytest.importorskip("custom_ops")


BF16 = torch.bfloat16
FP16 = torch.float16
FP32 = torch.float32

# mantissa bits and minimum normal exponent per dtype, used for 32 * ULP.
_DTYPE_INFO = {
    BF16: dict(rtol=2.0 ** -7, atol=2.0 ** -7, max_abs=1e-1,
               mantissa=7, min_exp=-126),
    FP16: dict(rtol=2.0 ** -8, atol=2.0 ** -8, max_abs=5e-2,
               mantissa=10, min_exp=-14),
    FP32: dict(rtol=2.0 ** -13, atol=2.0 ** -13, max_abs=1e-2,
               mantissa=23, min_exp=-126),
}
REQUIRED_MATCHED_RATIO = 0.99


def _ulp_of_max(golden, dtype):
    """Spacing of the dtype at the largest |golden| element (32 ULP limit)."""
    info = _DTYPE_INFO[dtype]
    max_abs = float(golden.abs().max()) if golden.numel() else 0.0
    if max_abs <= 0.0:
        exp = info["min_exp"]
    else:
        exp = max(min(math.floor(math.log2(max_abs)), 127), info["min_exp"])
    return math.ldexp(1.0, exp - info["mantissa"])


def _max_abs_error_limit(golden, dtype):
    info = _DTYPE_INFO[dtype]
    return max(info["max_abs"], 32.0 * _ulp_of_max(golden, dtype))


def fused_gated_inject_group_rms_norm_golden(residual, output, gate, weight,
                                             epsilon=1e-6,
                                             add_gamma_offset=True):
    """Exact float64 CPU reference (same formula as the taskbook golden.py)."""
    orig_shape = tuple(residual.shape)
    group_size = int(output.shape[-1])
    num_streams = int(gate.shape[-1])
    width = int(orig_shape[-1])
    assert width == num_streams * group_size
    assert int(weight.numel()) == width

    num_tokens = residual.numel() // width
    res64 = residual.double().reshape(num_tokens, num_streams, group_size)
    out64 = output.double().reshape(num_tokens, 1, group_size)
    gate64 = gate.double().reshape(num_tokens, num_streams, 1)
    w64 = weight.double().reshape(1, num_streams, group_size)

    combined = res64 + gate64 * out64
    mean_sq = combined.square().mean(dim=-1, keepdim=True)
    inv_rms = torch.rsqrt(mean_sq + float(epsilon))
    gamma = (w64 + 1.0) if bool(add_gamma_offset) else w64
    normed = combined * inv_rms * gamma
    return normed.reshape(orig_shape), combined.reshape(orig_shape)


def _assert_mixed_tolerance(actual, golden, dtype, name):
    """Elementwise mixed-tolerance check with the taskbook thresholds."""
    assert actual.dtype == dtype, (
        f"{name}: dtype {actual.dtype} != expected {dtype}")
    assert tuple(actual.shape) == tuple(golden.shape), (
        f"{name}: shape {tuple(actual.shape)} != golden {tuple(golden.shape)}")
    a = actual.double().reshape(-1)
    g = golden.reshape(-1)
    if g.numel() == 0:
        return
    diff = (a - g).abs()
    tol = _DTYPE_INFO[dtype]
    allowed = tol["atol"] + tol["rtol"] * g.abs()
    matched = diff <= allowed
    matched_ratio = float(matched.double().mean())
    # NaN comparisons are false: a handful of NaNs can pass the ratio gate
    # and NaN > limit is false, so reject non-finite errors explicitly.
    finite = bool(torch.isfinite(diff).all())
    max_abs = float(diff.max()) if finite else float("inf")
    limit = _max_abs_error_limit(golden, dtype)
    if not finite or matched_ratio < REQUIRED_MATCHED_RATIO or max_abs > limit:
        worst = (int(torch.flatnonzero(~torch.isfinite(diff))[0]) if not finite
                 else int(diff.argmax()))
        index = []
        rem = worst
        for dim in reversed(tuple(golden.shape)):
            index.append(rem % dim)
            rem //= dim
        index = tuple(reversed(index))
        pytest.fail(
            f"{name}: mixed-tolerance check failed "
            f"(dtype={dtype}, matched_ratio={matched_ratio:.6f} "
            f"< {REQUIRED_MATCHED_RATIO} or max_abs_error={max_abs:.6g} "
            f"> {limit:.6g}); worst element index={index}, "
            f"actual={float(a[worst])!r}, golden={float(g[worst])!r}, "
            f"allowed={float(allowed[worst])!r}")


def _make_inputs(leading, num_streams, group_size, dtype, seed,
                 residual_scale=1.0, gate_scale=1.0):
    generator = torch.Generator().manual_seed(seed)
    width = num_streams * group_size
    residual = (torch.randn(*leading, width, generator=generator) *
                residual_scale).to(dtype)
    output = torch.randn(*leading, group_size, generator=generator).to(dtype)
    gate = (torch.randn(*leading, num_streams, generator=generator) *
            gate_scale).to(dtype)
    weight = (torch.randn(width, generator=generator) * 0.5).to(dtype)
    return residual, output, gate, weight


def _check_outputs(normed, residual_out, normed_ref, residual_ref, dtype):
    _assert_mixed_tolerance(normed.cpu(), normed_ref, dtype, "normed")
    _assert_mixed_tolerance(residual_out.cpu(), residual_ref, dtype,
                            "residual_out")


def _run_and_check(residual, output, gate, weight, epsilon,
                   add_gamma_offset):
    dtype = residual.dtype
    normed_ref, residual_ref = fused_gated_inject_group_rms_norm_golden(
        residual, output, gate, weight, epsilon, add_gamma_offset)

    normed, residual_out = custom_ops.fused_gated_inject_group_rms_norm_npu(
        residual.npu(), output.npu(), gate.npu(), weight.npu(),
        epsilon, add_gamma_offset)
    torch.npu.synchronize()

    _check_outputs(normed, residual_out, normed_ref, residual_ref, dtype)
    return normed, residual_out


# (name, leading_shape, num_streams, group_size, epsilon)
# leading_shape is the shape of residual/output/gate without the last dim;
# rank 2 means leading=(T,), rank 3 means leading=(B, S).
CASES = [
    ("s1_t1_g2560", (1,), 1, 2560, 1e-6),
    ("s2_t3_g64", (3,), 2, 64, 1e-5),
    ("s4_t17_g195", (17,), 4, 195, 1e-6),
    ("s4_t256_g2560", (256,), 4, 2560, 1e-5),
    ("s1_t1024_g2560", (1024,), 1, 2560, 1e-6),
    ("s4_t17_g3584", (17,), 4, 3584, 1e-5),
    ("s8_t3_g4096", (3,), 8, 4096, 1e-6),
    ("s2_t256_g5120", (256,), 2, 5120, 1e-6),
    ("s4_t17_g8192", (17,), 4, 8192, 1e-5),
    ("s8_rank3_2x3_g512", (2, 3), 8, 512, 1e-6),
    ("s2_rank3_2x2_g3072", (2, 2), 2, 3072, 1e-5),
]


@pytest.mark.parametrize("dtype", [BF16, FP16, FP32], ids=["bf16", "fp16", "fp32"])
@pytest.mark.parametrize("add_gamma_offset", [False, True], ids=["no_offset", "offset"])
@pytest.mark.parametrize(
    "name,leading,num_streams,group_size,epsilon", CASES,
    ids=[case[0] for case in CASES])
def test_fused_gated_inject_group_rms_norm(name, leading, num_streams,
                                           group_size, epsilon,
                                           add_gamma_offset, dtype):
    torch.manual_seed(20261215)
    residual, output, gate, weight = _make_inputs(
        leading, num_streams, group_size, dtype, seed=20261215)
    normed, residual_out = _run_and_check(
        residual, output, gate, weight, epsilon, add_gamma_offset)

    assert tuple(normed.shape) == tuple(residual.shape)
    assert tuple(residual_out.shape) == tuple(residual.shape)
    assert normed.dtype == dtype
    assert residual_out.dtype == dtype
    del name


@pytest.mark.parametrize("dtype", [BF16, FP16, FP32], ids=["bf16", "fp16", "fp32"])
@pytest.mark.parametrize("add_gamma_offset", [False, True], ids=["no_offset", "offset"])
@pytest.mark.parametrize("epsilon", [1e-6, 1e-5], ids=["eps1e-6", "eps1e-5"])
def test_near_zero_stability(dtype, add_gamma_offset, epsilon):
    """residual scaled to 1e-3 with an all-zero gate: near-zero variance path."""
    residual, output, gate, weight = _make_inputs(
        (17,), 4, 195, dtype, seed=7, residual_scale=1e-3, gate_scale=0.0)
    _run_and_check(residual, output, gate, weight, epsilon, add_gamma_offset)


@pytest.mark.parametrize("dtype", [BF16, FP16, FP32], ids=["bf16", "fp16", "fp32"])
def test_empty_tensor(dtype):
    """num_tokens == 0 must return empty outputs without launching a kernel."""
    group_size, num_streams = 2560, 4
    width = num_streams * group_size
    residual = torch.empty(0, width, dtype=dtype).npu()
    output = torch.empty(0, group_size, dtype=dtype).npu()
    gate = torch.empty(0, num_streams, dtype=dtype).npu()
    weight = torch.ones(width, dtype=dtype).npu()

    normed, residual_out = custom_ops.fused_gated_inject_group_rms_norm_npu(
        residual, output, gate, weight, 1e-6, True)
    torch.npu.synchronize()
    assert normed.numel() == 0
    assert residual_out.numel() == 0
    assert tuple(normed.shape) == (0, width)
    assert tuple(residual_out.shape) == (0, width)
    assert normed.dtype == dtype
    assert residual_out.dtype == dtype


@pytest.mark.parametrize("dtype", [BF16, FP32], ids=["bf16", "fp32"])
def test_rank3_empty_tensor(dtype):
    group_size, num_streams = 512, 8
    width = num_streams * group_size
    residual = torch.empty(2, 0, width, dtype=dtype).npu()
    output = torch.empty(2, 0, group_size, dtype=dtype).npu()
    gate = torch.empty(2, 0, num_streams, dtype=dtype).npu()
    weight = torch.ones(width, dtype=dtype).npu()

    normed, residual_out = custom_ops.fused_gated_inject_group_rms_norm_npu(
        residual, output, gate, weight, 1e-5, False)
    torch.npu.synchronize()
    assert tuple(normed.shape) == (2, 0, width)
    assert tuple(residual_out.shape) == (2, 0, width)


def test_non_contiguous_inputs():
    """Strided views must be accepted through the AutoContiguous adaptation."""
    tokens, num_streams, group_size = 4, 4, 256
    dtype = FP32
    width = num_streams * group_size

    residual = torch.randn(tokens, 2 * width).npu()[:, ::2]
    output = torch.randn(tokens, 2 * group_size).npu()[:, ::2]
    gate = torch.randn(tokens, 2 * num_streams).npu()[:, ::2]
    weight = torch.randn(2 * width).npu()[::2]
    assert not residual.is_contiguous()
    assert not output.is_contiguous()
    assert not gate.is_contiguous()
    assert not weight.is_contiguous()

    normed_ref, residual_ref = fused_gated_inject_group_rms_norm_golden(
        residual.cpu(), output.cpu(), gate.cpu(), weight.cpu(), 1e-6, True)
    normed, residual_out = custom_ops.fused_gated_inject_group_rms_norm_npu(
        residual, output, gate, weight, 1e-6, True)
    torch.npu.synchronize()
    _check_outputs(normed, residual_out, normed_ref, residual_ref, dtype)


def test_deterministic_repeat():
    residual, output, gate, weight = _make_inputs(
        (17,), 2, 195, BF16, seed=99)
    normed_a, residual_a = _run_and_check(
        residual, output, gate, weight, 1e-6, True)
    normed_b, residual_b = _run_and_check(
        residual, output, gate, weight, 1e-6, True)
    assert torch.equal(normed_a, normed_b)
    assert torch.equal(residual_a, residual_b)


def _valid_inputs(dtype=FP32):
    residual, output, gate, weight = _make_inputs((4,), 4, 256, dtype, seed=11)
    return [t.npu() for t in (residual, output, gate, weight)]


def _cpu_inputs(dtype=FP32):
    return _make_inputs((4,), 4, 256, dtype, seed=11)


INVALID_CASES = [
    ("residual_rank1", lambda r, o, g, w: (r.reshape(-1), o.reshape(-1),
                                           g.reshape(-1), w),
     "at least 2D"),
    ("weight_rank2", lambda r, o, g, w: (r, o, g, w.view(1, -1)),
     "weight must be 1D"),
    ("output_rank_mismatch", lambda r, o, g, w: (r, o.unsqueeze(0), g, w),
     "same rank"),
    ("leading_dim_mismatch", lambda r, o, g, w: (r, o, g[:3], w),
     "leading dimensions"),
    ("residual_width_mismatch", lambda r, o, g, w: (r[:, :-4], o, g, w),
     "residual last dim"),
    ("weight_length_mismatch", lambda r, o, g, w: (r, o, g, w[:-1]),
     "weight numel"),
    ("weight_dtype_mismatch", lambda r, o, g, w: (r, o, g, w.half()),
     "dtype"),
]


@pytest.mark.parametrize("case_id,mutator,match", INVALID_CASES,
                         ids=[case[0] for case in INVALID_CASES])
def test_invalid_inputs_rejected(case_id, mutator, match):
    tensors = [t.npu() for t in _cpu_inputs()]
    residual, output, gate, weight = mutator(*tensors)
    with pytest.raises(RuntimeError, match=match):
        custom_ops.fused_gated_inject_group_rms_norm_npu(
            residual, output, gate, weight, 1e-6, True)
    del case_id


def test_zero_group_size_rejected():
    residual = torch.empty(4, 0).npu()
    output = torch.empty(4, 0).npu()
    gate = torch.empty(4, 1).npu()
    weight = torch.empty(0).npu()
    with pytest.raises(RuntimeError, match="group_size must be positive"):
        custom_ops.fused_gated_inject_group_rms_norm_npu(
            residual, output, gate, weight, 1e-6, True)


def test_unsupported_dtype_rejected():
    residual, output, gate, weight = _cpu_inputs(torch.float64)
    with pytest.raises(RuntimeError, match="BFLOAT16, FLOAT16 or FLOAT32"):
        custom_ops.fused_gated_inject_group_rms_norm_npu(
            residual.npu(), output.npu(), gate.npu(), weight.npu(), 1e-6, True)


def test_cpu_tensor_rejected():
    residual, output, gate, weight = _cpu_inputs()
    with pytest.raises(RuntimeError, match="must be on NPU"):
        custom_ops.fused_gated_inject_group_rms_norm_npu(
            residual, output.npu(), gate.npu(), weight.npu(), 1e-6, True)


@pytest.mark.parametrize(
    "epsilon", [0.0, -1e-6, float("nan"), float("inf"), 1e-300],
    ids=["zero", "negative", "nan", "inf", "underflow_fp32"])
def test_invalid_epsilon_rejected(epsilon):
    residual, output, gate, weight = (t.npu() for t in _cpu_inputs())
    with pytest.raises(RuntimeError, match="epsilon"):
        custom_ops.fused_gated_inject_group_rms_norm_npu(
            residual, output, gate, weight, epsilon, True)
