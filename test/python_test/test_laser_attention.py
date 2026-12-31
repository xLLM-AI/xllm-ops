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
"""Tests for the laser_attention operator.

laser_attention is a standard (dense, non-causal) flash-attention kernel used
by the wan2.2 model. Inputs query/key/value use the BNSD layout
([batch, head_num, seq_len, head_dim]) in fp16/bf16. The kernel computes:

    scores = query @ key^T * scale_value          # [B, N, Sq, Sk]
    probs  = softmax(scores, dim=-1)
    attention_out = probs @ value                  # [B, N, Sq, D]  (fp32)
    softmax_log_max_sum = logsumexp(scores, -1) if return_lse else None    # [B, N, Sq]      (fp32)

Internally the kernel accumulates in fp16, so the golden reference is computed
in fp16 for the matmuls and softmax to stay close to the device numerics.
"""

import math
import os

import pytest
import torch

torch_npu = pytest.importorskip("torch_npu")
custom_ops = pytest.importorskip("custom_ops")


def _laser_attention_golden(query, key, value, scale_value):
    """Reference implementation in fp16 to match the on-device numerics.

    query/key/value: [B, N, S, D] fp16 tensors.
    Returns (softmax_log_max_sum [B, N, S] fp32, attention_out [B, N, S, D] fp32).
    """
    q = query.to(torch.float32)
    k = key.to(torch.float32)
    v = value.to(torch.float32)

    scores = torch.matmul(q, k.transpose(-1, -2)) * scale_value  # [B,N,Sq,Sk]
    row_max = scores.max(dim=-1, keepdim=True).values            # [B,N,Sq,1]
    exp_scores = torch.exp(scores - row_max)
    row_sum = exp_scores.sum(dim=-1, keepdim=True)               # [B,N,Sq,1]
    probs = exp_scores / row_sum
    attention_out = torch.matmul(probs, v)                       # [B,N,Sq,D]

    # standard log-sum-exp: max + log(sum(exp(x - max)))
    log_max_sum = (row_max + torch.log(row_sum)).squeeze(-1)     # [B,N,Sq]
    return log_max_sum.to(torch.float32), attention_out.to(torch.float32)


@pytest.mark.parametrize(
    "batch, head_num, seq_len, head_dim, dtype",
    [
        (1, 8, 128, 128, torch.float16),
        (2, 8, 256, 128, torch.float16),
        (1, 16, 512, 128, torch.float16),
        (1, 3, 1024, 128, torch.bfloat16),
    ],
)
def test_laser_attention_npu(batch, head_num, seq_len, head_dim, dtype):
    try:
        device_id = int(os.getenv("NPU_DEVICE_ID", os.getenv("ASCEND_DEVICE_ID", "0")))
        torch_npu.npu.set_device(device_id)
    except Exception as exc:
        pytest.skip(f"NPU device not available: {exc}")

    torch.manual_seed(2026)
    scale_value = 1.0 / (head_dim ** 0.5)
    shape = (batch, head_num, seq_len, head_dim)
    query = (torch.randn(shape, dtype=torch.float32) * 0.1).to(dtype)
    key = (torch.randn(shape, dtype=torch.float32) * 0.1).to(dtype)
    value = (torch.randn(shape, dtype=torch.float32) * 0.1).to(dtype)

    exp_lse, exp_out = _laser_attention_golden(query, key, value, scale_value)

    args = (query.npu(), key.npu(), value.npu(), scale_value, head_num)
    default_lse, default_out = custom_ops.laser_attention_npu(*args)
    assert default_lse is None
    lse_npu, out_npu = custom_ops.laser_attention_npu(*args, return_lse=True)
    torch.testing.assert_close(default_out.cpu(), out_npu.cpu(), atol=0, rtol=0)

    out_npu = out_npu.cpu().to(torch.float32)
    lse_npu = lse_npu.cpu().to(torch.float32)

    # attention_out is the primary output; fp16 internal accumulation warrants a loose tolerance.
    torch.testing.assert_close(out_npu, exp_out, atol=6e-2, rtol=6e-2)
    # softmax_log_max_sum is the log-sum-exp of the scaled scores, one value per query row.
    # Ring attention weighs the partial output of each K/V block with it, so it must be
    # written; the scores are accumulated in fp16, hence the loose absolute tolerance.
    torch.testing.assert_close(lse_npu, exp_lse, atol=5e-2, rtol=1e-2)


@pytest.fixture
def a3_device():
    """Full-layout device fixture: A3 and A5 both implement BNSD / raw BSND."""
    torch_npu.npu.set_device(int(os.getenv("NPU_DEVICE_ID", os.getenv("ASCEND_DEVICE_ID", "0"))))
    name = torch_npu.npu.get_device_name()
    if "910_93" not in name and "910C" not in name and "950" not in name:
        pytest.skip("Mixed Q/K and V dtypes and raw BSND require Ascend A3 or A5")


def test_laser_attention_ring_lse(a3_device):
    """Merge two disjoint K/V blocks using only each block's output and LSE."""
    torch.manual_seed(12345)
    heads, rows, dim = 3, 512, 128
    q = (torch.randn(1, heads, rows, dim) * 0.25).bfloat16()
    k = (torch.randn(2, 1, rows, dim) * 0.25).bfloat16()
    v = (torch.randn(2, 1, rows, dim) * 0.25).half()
    # Unequal softmax masses make an unweighted average fail this test.
    k[1] += 0.5
    v[1] += 0.75
    scale = dim ** -0.5
    q_npu = q.npu()
    stats, outputs = [], []
    for ki, vi in zip(k.split(1), v.split(1)):
        args = (q_npu, ki.npu(), vi.npu(), scale, heads)
        absent, plain = custom_ops.laser_attention_npu(*args, return_lse=False)
        assert absent is None
        lse, partial = custom_ops.laser_attention_npu(*args, return_lse=True)
        torch.testing.assert_close(plain.cpu(), partial.cpu(), atol=0, rtol=0)
        expected_lse, _ = _laser_attention_golden(q, ki, vi, scale)
        torch.testing.assert_close(lse.cpu(), expected_lse, atol=5e-2, rtol=1e-2)
        stats.append(lse)
        outputs.append(partial)
    # With log(sum(exp(scores))) as the log weight, the multiplicative factor is one.
    log_weights = torch.cat(stats)
    merged = custom_ops.ring_attention_merge_npu(
        torch.cat(outputs), log_weights, torch.ones_like(log_weights))
    _, expected = _laser_attention_golden(
        q, k.view(1, 1, -1, dim), v.view(1, 1, -1, dim), scale)
    torch.testing.assert_close(merged.cpu().float(), expected[0], atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize(
    "heads,kv_heads,sq,skv",
    [(3, 1, 257, 513), (4, 2, 257, 513), (6, 2, 257, 513), (48, 16, 257, 513),
     (2, 2, 513, 257), (3, 1, 256, 256)],
)
def test_laser_attention_raw_bsnd(a3_device, heads, kv_heads, sq, skv):
    torch.manual_seed(2026)
    q = torch.randn(2, sq, heads, 128).bfloat16()
    k = torch.randn(2, skv, kv_heads, 128).bfloat16()
    v = torch.randn_like(k)
    scale = 128 ** -0.5
    args = q.npu(), k.npu(), v.npu(), scale, heads
    absent, plain = custom_ops.laser_attention_npu(*args, input_layout="BSND")
    stats, out = custom_ops.laser_attention_npu(*args, input_layout="BSND", return_lse=True)
    assert absent is None and out.dtype == q.dtype and out.is_contiguous()
    torch.testing.assert_close(plain.cpu(), out.cpu(), rtol=0, atol=0)
    keys, values = (x.transpose(1, 2).float().repeat_interleave(heads // kv_heads, 1) for x in (k, v))
    scores = (q.transpose(1, 2).float() @ keys.transpose(-1, -2)) * scale
    expected = (scores.softmax(-1) @ values).transpose(1, 2)
    torch.testing.assert_close(out.cpu().float(), expected, rtol=0.01, atol=0.003)
    torch.testing.assert_close(stats.cpu(), scores.logsumexp(-1), rtol=0, atol=0.01)

    # A raw QK score above FP16 range must be scaled before Fixpipe writes it.
    if heads == 3 and sq != skv:
        q.zero_()
        k.zero_()
        q[:, :, :, 0] = 300
        k[:, 0, :, 0] = 300
        lse, out = custom_ops.laser_attention_npu(
            q.npu(), k.npu(), v.npu(), scale, heads, input_layout="BSND", return_lse=True
        )
        assert torch.isfinite(lse.cpu()).all()
        torch.testing.assert_close(out.cpu(), v[:, :1].expand_as(q), rtol=0, atol=0)


@pytest.mark.parametrize(
    "heads,scale",
    [(3, 65504 / 65536), (3, 1.0), (3, -1.0), (3, 2.0), (3, 65504.0), (512, 1.0)],
)
def test_laser_attention_bsnd_scale(a3_device, heads, scale):
    """Exercise the FP16 compensation boundary and the wide-stride Q fallback."""
    # Row 0 catches 0 * inf. Row 1 checks that changing the K divisor
    # preserves non-uniform attention, including the sign of the scale.
    q = torch.zeros(1, 2, heads, 128, dtype=torch.bfloat16)
    q[:, 1, :, 0] = 1.0 if abs(scale) <= 2 else 2 ** -14
    k = torch.zeros(1, 256, 1, 128, dtype=q.dtype)
    k[:, :128, :, 0] = 1.0
    v = torch.zeros_like(k)
    v[:, :128] = 1.0
    lse, out = custom_ops.laser_attention_npu(
        q.npu(), k.npu(), v.npu(), scale, heads, input_layout="BSND", return_lse=True
    )
    ref_lse, ref_out = _laser_attention_golden(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), scale
    )
    torch.testing.assert_close(lse.cpu(), ref_lse, rtol=0, atol=0.01)
    torch.testing.assert_close(out.cpu().float(), ref_out.transpose(1, 2), rtol=0.01, atol=0.003)


@pytest.mark.parametrize("kv_rows", [256, 257, 8192, 8193])
def test_laser_attention_bsnd_extreme_scores(a3_device, kv_rows):
    # One positive score overflows FP16 after scaling. The other is below
    # -60000, so a finite padding sentinel would steal the attention mass.
    q = torch.zeros(1, 2, 3, 128, dtype=torch.bfloat16)
    q[:, 0, :, 0] = 256
    q[:, 1, :, 0] = -248
    k = torch.zeros(1, kv_rows, 1, 128, dtype=q.dtype)
    k[..., 0] = 256
    v = torch.ones_like(k)
    args = q.npu(), k.npu(), v.npu(), 1.0, 3
    expected = q[..., 0].float().transpose(1, 2) * 256 + math.log(kv_rows)
    for return_lse in (False, True):
        lse, out = custom_ops.laser_attention_npu(
            *args, input_layout="BSND", return_lse=return_lse
        )
        torch.testing.assert_close(out.cpu(), torch.ones_like(q), rtol=0, atol=0)
        if return_lse:
            torch.testing.assert_close(lse.cpu(), expected, rtol=0, atol=0.01)


def test_laser_attention_mixed_large_scale(a3_device):
    # The scalar itself must not narrow to infinity before multiplying zero.
    q = torch.zeros(1, 3, 256, 128, dtype=torch.bfloat16)
    k = torch.zeros(1, 1, 256, 128, dtype=q.dtype)
    v = torch.ones_like(k, dtype=torch.float16)
    lse, out = custom_ops.laser_attention_npu(
        q.npu(), k.npu(), v.npu(), 65536.0, 3, return_lse=True
    )
    torch.testing.assert_close(out.cpu(), torch.ones_like(q), rtol=0, atol=0)
    torch.testing.assert_close(lse.cpu(), torch.full_like(lse.cpu(), math.log(256)), rtol=0, atol=0.01)


def _pack_value_v16(value):
    """Prepack [B, Nkv, S, 128] fp16 V into BNSD_V16 fractals [S/16, D/16, 16, 16]."""
    b, kvh, s, d = value.shape
    assert d == 128 and s % 16 == 0
    return (value.reshape(b, kvh, s // 16, 16, d // 16, 16)
            .permute(0, 1, 2, 4, 3, 5)
            .contiguous()
            .reshape(b, kvh, s, d))


@pytest.mark.parametrize("batch,seq_len", [(1, 256), (1, 512), (2, 256)])
def test_laser_attention_bnsd_v16(a3_device, batch, seq_len):
    """BNSD_V16: mixed BNSD Q/K with prepacked fp16 V (headNum=3, kvHeads=1)."""
    torch.manual_seed(4242)
    heads = 3
    q = (torch.randn(batch, heads, seq_len, 128) * 0.5).bfloat16()
    k = (torch.randn(batch, 1, seq_len, 128) * 0.5).bfloat16()
    v = (torch.randn(batch, 1, seq_len, 128) * 0.5).half()
    scale = 128 ** -0.5
    packed = _pack_value_v16(v)
    args = q.npu(), k.npu(), packed.npu(), scale, heads
    absent, plain = custom_ops.laser_attention_npu(*args, input_layout="BNSD_V16")
    lse, out = custom_ops.laser_attention_npu(*args, input_layout="BNSD_V16", return_lse=True)
    assert absent is None and out.dtype == torch.bfloat16 and out.is_contiguous()
    torch.testing.assert_close(plain.cpu(), out.cpu(), rtol=0, atol=0)
    expected_lse, expected = _laser_attention_golden(
        q, k.expand(batch, heads, -1, -1), v.expand(batch, heads, -1, -1), scale
    )
    torch.testing.assert_close(out.cpu().float(), expected, rtol=0.01, atol=0.003)
    torch.testing.assert_close(lse.cpu(), expected_lse, rtol=0, atol=0.01)
