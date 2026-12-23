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

import os

import pytest
import torch

torch_npu = pytest.importorskip("torch_npu")
custom_ops = pytest.importorskip("custom_ops")


def _get_device():
    """Get NPU device, skip test if unavailable."""
    try:
        device_id = int(os.getenv("NPU_DEVICE_ID",
                                  os.getenv("ASCEND_DEVICE_ID", "0")))
        torch_npu.npu.set_device(device_id)
        return True
    except Exception as e:  # pragma: no cover - environment dependent
        pytest.skip(f"NPU device not available: {e}")
        return False


def fused_matmul_add_rms_norm_bias_torch(x, weight, residual, gamma, beta,
                                         eps=1e-6, row_ids=None):
    """Reference matching kernel semantics: bf16 projection (FIX rounding
    boundary), fp32 add + RMSNorm + scale (+beta), bf16 y/x_out, fp32 rstd.
    x is [rows, hidden] or [batch, seq, hidden]; residual matches x leading
    dims + [columns]; outputs are flattened [rows, ...]."""
    hidden = x.shape[-1]
    columns = weight.shape[0]
    x_flat = x.reshape(-1, hidden)
    residual_flat = residual.reshape(-1, columns)
    if row_ids is not None:
        idx = torch.tensor(row_ids, dtype=torch.long)
        x_flat = x_flat[idx]
        residual_flat = residual_flat[idx]
    proj = torch.matmul(x_flat.float(), weight.float().t()).to(torch.bfloat16)
    xf = proj.float() + residual_flat.float()
    x_out = xf.to(torch.bfloat16)
    var = xf.pow(2).mean(dim=-1, keepdim=True)
    rstd = torch.rsqrt(var + eps)
    y = xf * rstd * gamma.float()
    if beta is not None:
        y = y + beta.float()
    return y.to(torch.bfloat16), rstd, x_out


# (name, rows, hidden, columns, has_beta, eps, full_ref)
CASES = [
    # Profiling shapes: decode 16x4096x4096 and 16x12288x4096
    ("decode_r16_c4096", 16, 4096, 4096, 0, 1e-6, True),
    ("decode_r16_c4096_beta", 16, 4096, 4096, 1, 1e-6, True),
    # Row sweep: tail tiles, CV 1:1 decode (<=32), CV 1:2 prefill
    ("r1", 1, 4096, 4096, 0, 1e-6, True),
    ("r31", 31, 4096, 4096, 0, 1e-6, True),
    ("r32", 32, 4096, 4096, 0, 1e-6, True),
    ("r33", 33, 4096, 4096, 0, 1e-6, True),
    ("r63", 63, 4096, 4096, 0, 1e-6, True),
    ("r64", 64, 4096, 4096, 0, 1e-6, True),
    ("r65", 65, 4096, 4096, 0, 1e-6, True),
    ("r127", 127, 4096, 4096, 0, 1e-6, True),
    ("r128", 128, 4096, 4096, 0, 1e-6, True),
    ("r129", 129, 4096, 4096, 0, 1e-6, False),
    ("r255", 255, 4096, 4096, 0, 1e-6, False),
    ("r256", 256, 4096, 4096, 0, 1e-6, False),
    ("r257", 257, 4096, 4096, 0, 1e-6, False),
    ("r300", 300, 4096, 4096, 0, 1e-6, False),
    ("r513", 513, 4096, 4096, 0, 1e-6, False),
    ("r1000", 1000, 4096, 4096, 0, 1e-6, False),
    ("r9008_prefill", 9008, 4096, 4096, 0, 1e-6, False),
    ("r9008_prefill_beta", 9008, 4096, 4096, 1, 1e-6, False),
    # Epsilon variants
    ("eps_1e-5", 16, 4096, 4096, 0, 1e-5, True),
    ("eps_0", 16, 4096, 4096, 0, 0.0, True),
    # Column variants: tails, non-64-aligned, large N
    ("c300_tail", 16, 512, 300, 0, 1e-6, True),
    ("c1000_tail", 16, 512, 1000, 1, 1e-6, True),
    ("c512", 16, 512, 512, 0, 1e-6, True),
    ("c1024", 64, 1024, 1024, 0, 1e-6, True),
    ("c2048", 16, 2048, 2048, 0, 1e-6, True),
    ("c8192", 16, 512, 8192, 0, 1e-6, True),
    # Hidden variants: K tails
    ("h300_tail", 16, 300, 512, 0, 1e-6, True),
    ("h512", 16, 512, 4096, 0, 1e-6, True),
    ("h1024", 16, 1024, 4096, 0, 1e-6, True),
    ("h2048", 16, 2048, 4096, 0, 1e-6, True),
]


def _sample_rows(rows):
    ids = [0, 1, 17, 31, 32, 33, 63, 64, 65, 127, 128, rows // 2,
           rows - 49, rows - 48, rows - 2, rows - 1]
    return sorted({min(max(r, 0), rows - 1) for r in ids})


def _check_outputs(y_npu, rstd_npu, xout_npu, y_ref, rstd_ref, xout_ref,
                   columns, row_ids):
    y_got = y_npu.cpu()
    rstd_got = rstd_npu.cpu()
    xout_got = xout_npu.cpu()
    if row_ids is not None:
        idx = torch.tensor(row_ids, dtype=torch.long)
        y_got = y_got[idx]
        rstd_got = rstd_got[idx]
        xout_got = xout_got[idx]
    assert tuple(y_got.shape) == (y_ref.shape[0], columns)
    assert tuple(rstd_got.shape) == (rstd_ref.shape[0], 1)
    assert tuple(xout_got.shape) == (xout_ref.shape[0], columns)
    torch.testing.assert_close(
        xout_got.float(), xout_ref.float(), atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(
        y_got.float(), y_ref.float(), atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(
        rstd_got.float(), rstd_ref.float(), atol=2e-3, rtol=2e-3)


@pytest.mark.parametrize(
    "name,rows,hidden,columns,has_beta,eps,full_ref", CASES)
def test_fused_matmul_add_rms_norm_bias(name, rows, hidden, columns,
                                        has_beta, eps, full_ref):
    if not _get_device():
        return

    torch.manual_seed(20261222)
    x = (torch.randn(rows, hidden, dtype=torch.float32) * 0.7).to(torch.bfloat16)
    weight = (torch.randn(columns, hidden, dtype=torch.float32) * 0.05).to(torch.bfloat16)
    residual = (torch.randn(rows, columns, dtype=torch.float32) * 0.7).to(torch.bfloat16)
    gamma = (1.0 + 0.2 * torch.randn(columns, dtype=torch.float32)).to(torch.bfloat16)
    if has_beta:
        beta = (torch.randn(columns, dtype=torch.float32) * 0.1).to(torch.bfloat16)
    else:
        beta = None

    row_ids = None if full_ref else _sample_rows(rows)
    y_ref, rstd_ref, xout_ref = fused_matmul_add_rms_norm_bias_torch(
        x, weight, residual, gamma, beta, eps=eps, row_ids=row_ids)

    y_npu, rstd_npu, xout_npu = custom_ops.fused_matmul_add_rms_norm_bias_npu(
        x.npu(),
        weight.npu(),
        residual.npu(),
        gamma.npu(),
        None if beta is None else beta.npu(),
        eps,
    )
    torch.npu.synchronize()

    assert tuple(y_npu.shape) == (rows, columns)
    assert tuple(rstd_npu.shape) == (rows, 1)
    assert tuple(xout_npu.shape) == (rows, columns)
    _check_outputs(y_npu, rstd_npu, xout_npu, y_ref, rstd_ref, xout_ref,
                   columns, row_ids)


# (name, batch, seq, hidden, columns, has_beta, eps, full_ref)
MULTIBATCH_CASES = [
    ("mb_b2_s17_c4096", 2, 17, 4096, 4096, 0, 1e-6, True),
    ("mb_b3_s65_c4096", 3, 65, 4096, 4096, 0, 1e-6, True),
    ("mb_b4_s128_c4096_beta", 4, 128, 4096, 4096, 1, 1e-6, False),
    ("mb_b5_s1_decode_c4096", 5, 1, 4096, 4096, 0, 1e-6, True),
    ("mb_b2_s300_c4096", 2, 300, 4096, 4096, 0, 1e-6, False),
    ("mb_b2_s64_hidden2048_c2048", 2, 64, 2048, 2048, 0, 1e-6, True),
    ("mb_b1_s63_c4096", 1, 63, 4096, 4096, 0, 1e-6, True),
    ("mb_b8_s16_decode_c4096_beta", 8, 16, 4096, 4096, 1, 1e-6, True),
    ("mb_b2_s16_c300_tail", 2, 16, 512, 300, 0, 1e-6, True),
    ("mb_b3_s33_h300_c8192", 3, 33, 300, 8192, 0, 1e-6, False),
    # batch up to 32 (rows = batch*seq flattened)
    ("mb_b16_s16_c4096", 16, 16, 4096, 4096, 0, 1e-6, False),
    ("mb_b32_s1_decode_c4096_beta", 32, 1, 4096, 4096, 1, 1e-6, True),
    ("mb_b32_s16_c4096_beta", 32, 16, 4096, 4096, 1, 1e-6, False),
    ("mb_b32_s17_c300_tail", 32, 17, 512, 300, 0, 1e-6, True),
    ("mb_b32_s33_h300_c8192", 32, 33, 300, 8192, 0, 1e-6, False),
    ("mb_b32_s64_c2048_h2048", 32, 64, 2048, 2048, 0, 1e-6, False),
]


@pytest.mark.parametrize(
    "name,batch,seq,hidden,columns,has_beta,eps,full_ref", MULTIBATCH_CASES)
def test_fused_matmul_add_rms_norm_bias_multibatch(
        name, batch, seq, hidden, columns, has_beta, eps, full_ref):
    if not _get_device():
        return

    torch.manual_seed(20261222)
    rows = batch * seq
    x = (torch.randn(batch, seq, hidden, dtype=torch.float32) * 0.7).to(torch.bfloat16)
    weight = (torch.randn(columns, hidden, dtype=torch.float32) * 0.05).to(torch.bfloat16)
    residual = (torch.randn(batch, seq, columns, dtype=torch.float32) * 0.7).to(torch.bfloat16)
    gamma = (1.0 + 0.2 * torch.randn(columns, dtype=torch.float32)).to(torch.bfloat16)
    if has_beta:
        beta = (torch.randn(columns, dtype=torch.float32) * 0.1).to(torch.bfloat16)
    else:
        beta = None

    row_ids = None if full_ref else _sample_rows(rows)
    y_ref, rstd_ref, xout_ref = fused_matmul_add_rms_norm_bias_torch(
        x, weight, residual, gamma, beta, eps=eps, row_ids=row_ids)

    y_npu, rstd_npu, xout_npu = custom_ops.fused_matmul_add_rms_norm_bias_npu(
        x.npu(),
        weight.npu(),
        residual.npu(),
        gamma.npu(),
        None if beta is None else beta.npu(),
        eps,
    )
    torch.npu.synchronize()

    # 3D [batch, seq, ...] inputs produce flattened [batch*seq, ...] outputs.
    assert tuple(y_npu.shape) == (rows, columns)
    assert tuple(rstd_npu.shape) == (rows, 1)
    assert tuple(xout_npu.shape) == (rows, columns)
    _check_outputs(y_npu, rstd_npu, xout_npu, y_ref, rstd_ref, xout_ref,
                   columns, row_ids)


# Host-side validation rejects: bad shapes/dtypes/attrs must fail before launch.
REJECT_CASES = [
    ("x_rank1", dict(x_shape=(4096,))),
    ("x_rank4", dict(x_shape=(1, 2, 8, 512))),
    ("x_hidden_mismatch", dict(x_hidden=2048)),
    ("x_dtype_fp32", dict(x_dtype=torch.float32)),
    ("weight_dtype_fp16", dict(weight_dtype=torch.float16)),
    ("weight_rank3", dict(weight_shape=(4096, 4096, 1))),
    ("residual_rows_mismatch", dict(residual_rows=15)),
    ("residual_cols_mismatch", dict(residual_cols=2048)),
    ("residual_dtype_fp32", dict(residual_dtype=torch.float32)),
    ("residual_rank_mismatch_3d_x", dict(x_shape=(2, 8, 512),
                                         residual_shape=(16, 512))),
    ("residual_batch_mismatch_3d", dict(x_shape=(2, 8, 512),
                                        residual_shape=(2, 7, 512))),
    ("residual_seq_mismatch_3d", dict(x_shape=(2, 8, 512),
                                      residual_shape=(3, 8, 512))),
    ("residual_cols_mismatch_3d", dict(x_shape=(2, 8, 512),
                                       residual_shape=(2, 8, 300))),
    ("gamma_len_mismatch", dict(gamma_len=2048)),
    ("gamma_rank2", dict(gamma_shape=(1, 4096))),
    ("gamma_dtype_fp32", dict(gamma_dtype=torch.float32)),
    ("beta_len_mismatch", dict(beta_shape=(2048,))),
    ("beta_dtype_fp32", dict(beta_dtype=torch.float32)),
    ("columns_over_ub_limit", dict(columns=8192 + 64, hidden=64,
                                   residual_cols=8192 + 64,
                                   gamma_len=8192 + 64)),
    ("epsilon_negative", dict(epsilon=-1e-6)),
]


@pytest.mark.parametrize("name,overrides", REJECT_CASES)
def test_fused_matmul_add_rms_norm_bias_reject_invalid(name, overrides):
    if not _get_device():
        return

    rows = overrides.get("rows", 16)
    hidden = overrides.get("hidden", 512)
    columns = overrides.get("columns", 512)
    x_shape = overrides.get("x_shape",
                            (rows, overrides.get("x_hidden", hidden)))
    weight_shape = overrides.get(
        "weight_shape", (columns, overrides.get("weight_hidden", hidden)))
    residual_shape = overrides.get(
        "residual_shape",
        (overrides.get("residual_rows", rows),
         overrides.get("residual_cols", columns)))
    gamma_shape = overrides.get(
        "gamma_shape", (overrides.get("gamma_len", columns),))

    x = torch.zeros(x_shape,
                    dtype=overrides.get("x_dtype", torch.bfloat16)).npu()
    weight = torch.zeros(
        weight_shape,
        dtype=overrides.get("weight_dtype", torch.bfloat16)).npu()
    residual = torch.zeros(
        residual_shape,
        dtype=overrides.get("residual_dtype", torch.bfloat16)).npu()
    gamma = torch.zeros(
        gamma_shape,
        dtype=overrides.get("gamma_dtype", torch.bfloat16)).npu()
    beta = None
    if "beta_shape" in overrides or "beta_dtype" in overrides:
        beta_shape = overrides.get("beta_shape", (columns,))
        beta = torch.zeros(
            beta_shape,
            dtype=overrides.get("beta_dtype", torch.bfloat16)).npu()
    eps = overrides.get("epsilon", 1e-6)

    with pytest.raises((RuntimeError, AssertionError)):
        custom_ops.fused_matmul_add_rms_norm_bias_npu(
            x, weight, residual, gamma, beta, eps)
        torch.npu.synchronize()


def test_fused_matmul_add_rms_norm_bias_empty_rows():
    """rows=0 short-circuits in the aclnn wrapper and returns empty outputs."""
    if not _get_device():
        return

    hidden, columns = 512, 512
    weight = torch.zeros(columns, hidden, dtype=torch.bfloat16)
    gamma = torch.ones(columns, dtype=torch.bfloat16)
    for x_shape, residual_shape in [
        ((0, hidden), (0, columns)),
        ((1, 0, hidden), (1, 0, columns)),
    ]:
        x = torch.zeros(x_shape, dtype=torch.bfloat16)
        residual = torch.zeros(residual_shape, dtype=torch.bfloat16)
        y_npu, rstd_npu, xout_npu = custom_ops.fused_matmul_add_rms_norm_bias_npu(
            x.npu(), weight.npu(), residual.npu(), gamma.npu(), None, 1e-6)
        torch.npu.synchronize()
        assert tuple(y_npu.shape) == (0, columns)
        assert tuple(rstd_npu.shape) == (0, 1)
        assert tuple(xout_npu.shape) == (0, columns)
