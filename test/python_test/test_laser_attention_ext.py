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
"""Extended laser_attention coverage for the A5 (Ascend950 / arch35) kernel.

Scenarios mirror the A3 host-reachable capability set (docs/design_a5_arch35.md
section 6): GQA, bf16 dense, mixed bf16 Q/K + fp16 V -> bf16 out, the A3
pre_tokens tail-mask formulas (which DIFFER per dtype), whole-block k-length
truncation, optional-input acceptance (ignored on A3 and A5 alike), and a
long-KV multi-beat case.

A3 tail-mask (visible columns, w = pre_tokens != INT32_MAX):
  fp16 / mixed: inv = (w >= 128 ? 128 : 0) + (256 - w) % 128   [half path]
  bf16:         inv = w                                        [-inf path]
  visible = floor(kSeqlen / 128) * 128 - inv
"""

import math
import os

import pytest
import torch

torch_npu = pytest.importorskip("torch_npu")
custom_ops = pytest.importorskip("custom_ops")

MAX_TOKEN = 2147483647


def _a3_visible_cols(k_seqlen, window_len, bf16_path):
    cols128 = (k_seqlen // 128) * 128
    if window_len == 0:
        return cols128
    if bf16_path:
        inv = window_len
    else:
        inv = (128 if window_len >= 128 else 0) + (256 - window_len) % 128
    return cols128 - inv


def _laser_attention_golden_ext(query, key, value, scale_value, g, visible, out_dtype):
    """Reference in fp32 with kv-head gather, column clipping and dtype cast.

    query: [B, Nq, Sq, D]; key/value: [B, Nkv, Skv, D]; g: head group size.
    Only columns [0, visible) enter the softmax (A3 tail-mask semantics).
    """
    b, nq, sq, d = query.shape
    q = query.to(torch.float32)
    kv_idx = torch.arange(nq) // g
    k = key.to(torch.float32)[:, kv_idx]          # [B, Nq, Skv, D]
    v = value.to(torch.float32)[:, kv_idx]
    scores = torch.matmul(q, k.transpose(-1, -2)) * scale_value  # [B,Nq,Sq,Skv]
    if visible < scores.shape[-1]:
        mask = torch.zeros_like(scores, dtype=torch.bool)
        mask[..., visible:] = True
        scores = scores.masked_fill(mask, float("-inf"))
    row_max = scores.amax(dim=-1, keepdim=True)
    exp_scores = torch.exp(scores - row_max)
    row_sum = exp_scores.sum(dim=-1, keepdim=True)
    probs = exp_scores / row_sum
    attn = torch.matmul(probs, v)
    return attn.to(torch.float32), out_dtype


def _run_npu(query, key, value, scale_value, head_num, **kwargs):
    device_id = int(os.getenv("NPU_DEVICE_ID", os.getenv("ASCEND_DEVICE_ID", "0")))
    torch_npu.npu.set_device(device_id)
    return custom_ops.laser_attention_npu(
        query.npu(), key.npu(), value.npu(), scale_value, head_num, **kwargs
    )


# ---------------------------------------------------------------- GQA --------
@pytest.mark.parametrize("q_dtype", [torch.float16, torch.bfloat16])
def test_laser_attention_gqa(q_dtype):
    torch.manual_seed(2026)
    b, nq, nkv, sq, d = 1, 8, 2, 256, 128
    g = nq // nkv
    scale = 1.0 / math.sqrt(d)
    q = (torch.randn(b, nq, sq, d, dtype=torch.float32) * 0.1).to(q_dtype)
    k = (torch.randn(b, nkv, sq, d, dtype=torch.float32) * 0.1).to(q_dtype)
    v = (torch.randn(b, nkv, sq, d, dtype=torch.float32) * 0.1).to(q_dtype)
    exp_out, _ = _laser_attention_golden_ext(q, k, v, scale, g, sq, torch.float32)
    lse, out = _run_npu(q, k, v, scale, nq, input_layout="BNSD")
    torch.testing.assert_close(out.cpu().to(torch.float32), exp_out, atol=6e-2, rtol=6e-2)


# --------------------------------------------------------------- mixed -------
def test_laser_attention_mixed():
    """bf16 Q/K + fp16 V -> bf16 attention_out (A3 key2 form)."""
    torch.manual_seed(2026)
    b, nq, nkv, sq, d = 1, 3, 1, 256, 128
    g = nq // nkv
    scale = 1.0 / math.sqrt(d)
    q = (torch.randn(b, nq, sq, d, dtype=torch.float32) * 0.1).to(torch.bfloat16)
    k = (torch.randn(b, nkv, sq, d, dtype=torch.float32) * 0.1).to(torch.bfloat16)
    v = (torch.randn(b, nkv, sq, d, dtype=torch.float32) * 0.1).to(torch.float16)
    exp_out, out_dtype = _laser_attention_golden_ext(q, k, v, scale, g, sq, torch.bfloat16)
    lse, out = _run_npu(q, k, v, scale, nq, input_layout="BNSD")
    assert out.dtype == torch.bfloat16, f"mixed output dtype: {out.dtype}"
    torch.testing.assert_close(out.cpu().to(torch.float32), exp_out, atol=6e-2, rtol=6e-2)


def test_laser_attention_mixed_batched():
    """Mixed BNSD must accept batch > 1 like A3 (#145 lifted the B=1 limit)."""
    torch.manual_seed(2026)
    b, nq, nkv, sq, d = 2, 3, 1, 256, 128
    g = nq // nkv
    scale = 1.0 / math.sqrt(d)
    q = (torch.randn(b, nq, sq, d, dtype=torch.float32) * 0.1).to(torch.bfloat16)
    k = (torch.randn(b, nkv, sq, d, dtype=torch.float32) * 0.1).to(torch.bfloat16)
    v = (torch.randn(b, nkv, sq, d, dtype=torch.float32) * 0.1).to(torch.float16)
    exp_out, out_dtype = _laser_attention_golden_ext(q, k, v, scale, g, sq, torch.bfloat16)
    lse, out = _run_npu(q, k, v, scale, nq, input_layout="BNSD", return_lse=True)
    assert out.dtype == torch.bfloat16, f"mixed output dtype: {out.dtype}"
    assert out.shape == (b, nq, sq, d)
    torch.testing.assert_close(out.cpu().to(torch.float32), exp_out, atol=6e-2, rtol=6e-2)
    torch.testing.assert_close(lse.cpu(), torch.logsumexp(
        torch.matmul(q.float(), k.float().repeat_interleave(g, dim=1).transpose(-1, -2)) * scale, dim=-1
    ), atol=5e-2, rtol=1e-2)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_laser_attention_q_truncation(dtype):
    """qSeqlen past the last whole 128 block behaves like A3: tail rows stay
    zero in the pre-zeroed output buffer (blockRows_ = Sq / 128)."""
    torch.manual_seed(2026)
    b, n, sq, sk, d = 1, 4, 300, 256, 128
    rows = (sq // 128) * 128
    scale = 1.0 / math.sqrt(d)
    q = (torch.randn(b, n, sq, d, dtype=torch.float32) * 0.1).to(dtype)
    k = (torch.randn(b, n, sk, d, dtype=torch.float32) * 0.1).to(dtype)
    v = (torch.randn(b, n, sk, d, dtype=torch.float32) * 0.1).to(dtype)
    exp_out, _ = _laser_attention_golden_ext(q[:, :, :rows], k, v, scale, 1, sk, torch.float32)
    lse, out = _run_npu(q, k, v, scale, n, input_layout="BNSD", return_lse=True)
    torch.testing.assert_close(out.cpu().to(torch.float32)[:, :, :rows], exp_out, atol=6e-2, rtol=6e-2)
    assert torch.equal(out.cpu()[..., rows:, :], torch.zeros_like(out.cpu()[..., rows:, :]))
    exp_lse = torch.logsumexp(torch.matmul(q[:, :, :rows].float(), k.float().transpose(-1, -2)) * scale, dim=-1)
    torch.testing.assert_close(lse.cpu()[..., :rows], exp_lse, atol=5e-2, rtol=1e-2)


def test_laser_attention_mixed_rejects_dropout():
    """A3 mixed rejects keep_prob != 1 and optional masks; A5 must match."""
    torch.manual_seed(2026)
    q = (torch.randn(1, 3, 256, 128) * 0.1).bfloat16()
    k = (torch.randn(1, 1, 256, 128) * 0.1).bfloat16()
    v = (torch.randn(1, 1, 256, 128) * 0.1).half()
    with pytest.raises(RuntimeError):
        _run_npu(q, k, v, 128 ** -0.5, 3, input_layout="BNSD", keep_prob=0.9)
    mask = torch.zeros(1, 3, 256, 256, dtype=torch.bfloat16)
    with pytest.raises(RuntimeError):
        _run_npu(q, k, v, 128 ** -0.5, 3, input_layout="BNSD", atten_mask=mask)


# ---------------------------------------------------- pre_tokens tail mask ---
@pytest.mark.parametrize("dtype,bf16_path", [
    (torch.float16, False),
    (torch.bfloat16, True),
])
def test_laser_attention_window(dtype, bf16_path):
    """A3 tail-mask formulas differ per dtype; both must be reproduced."""
    torch.manual_seed(2026)
    b, n, sq, sk, d = 1, 4, 256, 512, 128
    w = 210
    scale = 1.0 / math.sqrt(d)
    visible = _a3_visible_cols(sk, w, bf16_path)
    q = (torch.randn(b, n, sq, d, dtype=torch.float32) * 0.1).to(dtype)
    k = (torch.randn(b, n, sk, d, dtype=torch.float32) * 0.1).to(dtype)
    v = (torch.randn(b, n, sk, d, dtype=torch.float32) * 0.1).to(dtype)
    exp_out, _ = _laser_attention_golden_ext(q, k, v, scale, 1, visible, torch.float32)
    lse, out = _run_npu(q, k, v, scale, n, input_layout="BNSD", pre_tokens=w)
    torch.testing.assert_close(out.cpu().to(torch.float32), exp_out, atol=6e-2, rtol=6e-2)


# ---------------------------------------------------- k length truncation ----
def test_laser_attention_k_truncation():
    """kSeqlen past the last whole 128 block must not enter the softmax (A3
    blockCols = kSeq / 128 truncation)."""
    torch.manual_seed(2026)
    b, n, sq, sk, d = 1, 4, 128, 300, 128
    scale = 1.0 / math.sqrt(d)
    q = (torch.randn(b, n, sq, d, dtype=torch.float32) * 0.1).to(torch.float16)
    k = (torch.randn(b, n, sk, d, dtype=torch.float32) * 0.1).to(torch.float16)
    v = (torch.randn(b, n, sk, d, dtype=torch.float32) * 0.1).to(torch.float16)
    exp_out, _ = _laser_attention_golden_ext(q, k, v, scale, 1, 256, torch.float32)
    lse, out = _run_npu(q, k, v, scale, n, input_layout="BNSD")
    torch.testing.assert_close(out.cpu().to(torch.float32), exp_out, atol=6e-2, rtol=6e-2)


# --------------------------------------------- optional inputs (ignored) -----
def test_laser_attention_optional_inputs_ignored():
    """A3 accepts atten_mask/alibi/drop but never consumes them on host-
    reachable shapes; A5 must behave the same."""
    torch.manual_seed(2026)
    b, n, s, d = 1, 8, 128, 128
    scale = 1.0 / math.sqrt(d)
    q = (torch.randn(b, n, s, d, dtype=torch.float32) * 0.1).to(torch.float16)
    k = (torch.randn(b, n, s, d, dtype=torch.float32) * 0.1).to(torch.float16)
    v = (torch.randn(b, n, s, d, dtype=torch.float32) * 0.1).to(torch.float16)
    exp_out, _ = _laser_attention_golden_ext(q, k, v, scale, 1, s, torch.float32)

    # Random masks with extreme values: if they were applied, outputs would
    # differ from the plain dense result by far more than tolerance.
    atten = torch.full((b, n, s, s), -100.0, dtype=torch.float16)
    lse, out = _run_npu(q, k, v, scale, n, input_layout="BNSD", atten_mask=atten.npu())
    torch.testing.assert_close(out.cpu().to(torch.float32), exp_out, atol=6e-2, rtol=6e-2)


# ---------------------------------------------------------------- long kv ----
def test_laser_attention_long_kv():
    torch.manual_seed(2026)
    b, n, sq, sk, d = 1, 1, 128, 1024, 128
    scale = 1.0 / math.sqrt(d)
    q = (torch.randn(b, n, sq, d, dtype=torch.float32) * 0.1).to(torch.float16)
    k = (torch.randn(b, n, sk, d, dtype=torch.float32) * 0.1).to(torch.float16)
    v = (torch.randn(b, n, sk, d, dtype=torch.float32) * 0.1).to(torch.float16)
    exp_out, _ = _laser_attention_golden_ext(q, k, v, scale, 1, sk, torch.float32)
    lse, out = _run_npu(q, k, v, scale, n, input_layout="BNSD")
    torch.testing.assert_close(out.cpu().to(torch.float32), exp_out, atol=6e-2, rtol=6e-2)


# ------------------------------------------------------------ LSE contract ---
@pytest.mark.parametrize("q_dtype,v_dtype,out_dtype", [
    (torch.float16, torch.float16, torch.float32),
    (torch.bfloat16, torch.bfloat16, torch.float32),
    (torch.bfloat16, torch.float16, torch.bfloat16),
])
def test_laser_attention_lse(q_dtype, v_dtype, out_dtype):
    """A3/A5 contract: softmax_log_max_sum = row_max + ln(row_sum) in FP32,
    shaped [B, N, Sq]; requesting LSE must not change attention_out."""
    torch.manual_seed(2026)
    b, nq, nkv, sq, d = 1, 4, 2, 256, 128
    g = nq // nkv
    scale = 1.0 / math.sqrt(d)
    q = (torch.randn(b, nq, sq, d, dtype=torch.float32) * 0.1).to(q_dtype)
    k = (torch.randn(b, nkv, sq, d, dtype=torch.float32) * 0.1).to(q_dtype)
    v = (torch.randn(b, nkv, sq, d, dtype=torch.float32) * 0.1).to(v_dtype)
    exp_out, _ = _laser_attention_golden_ext(q, k, v, scale, g, sq, out_dtype)

    no_lse, out_plain = _run_npu(q, k, v, scale, nq, input_layout="BNSD", return_lse=False)
    assert no_lse is None
    lse, out = _run_npu(q, k, v, scale, nq, input_layout="BNSD", return_lse=True)
    assert lse is not None and lse.shape == (b, nq, sq) and lse.dtype == torch.float32
    torch.testing.assert_close(out.cpu().to(torch.float32), out_plain.cpu().to(torch.float32), atol=0, rtol=0)
    torch.testing.assert_close(out.cpu().to(torch.float32), exp_out, atol=6e-2, rtol=6e-2)

    kv_idx = torch.arange(nq) // g
    scores = torch.matmul(q.float(), k.float()[:, kv_idx].transpose(-1, -2)) * scale
    exp_lse = torch.logsumexp(scores, dim=-1)
    torch.testing.assert_close(lse.cpu(), exp_lse, atol=5e-2, rtol=1e-2)


def test_laser_attention_lse_window():
    """LSE must be reduced over the A3 visible columns only (pre_tokens tail mask)."""
    torch.manual_seed(2026)
    b, n, sq, sk, d = 1, 2, 128, 512, 128
    w = 210
    scale = 1.0 / math.sqrt(d)
    visible = _a3_visible_cols(sk, w, False)
    q = (torch.randn(b, n, sq, d, dtype=torch.float32) * 0.1).to(torch.float16)
    k = (torch.randn(b, n, sk, d, dtype=torch.float32) * 0.1).to(torch.float16)
    v = (torch.randn(b, n, sk, d, dtype=torch.float32) * 0.1).to(torch.float16)
    exp_out, _ = _laser_attention_golden_ext(q, k, v, scale, 1, visible, torch.float32)
    lse, out = _run_npu(q, k, v, scale, n, input_layout="BNSD", pre_tokens=w, return_lse=True)
    torch.testing.assert_close(out.cpu().to(torch.float32), exp_out, atol=6e-2, rtol=6e-2)
    scores = torch.matmul(q.float(), k.float().transpose(-1, -2)) * scale
    scores = scores.masked_fill(torch.arange(sk) >= visible, float("-inf"))
    torch.testing.assert_close(lse.cpu(), torch.logsumexp(scores, dim=-1), atol=5e-2, rtol=1e-2)
