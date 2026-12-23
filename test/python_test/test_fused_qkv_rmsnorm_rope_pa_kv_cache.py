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

HEAD_DIM = 128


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


def _make_cos_sin_cache(rope_dim, max_pos):
    """[max_pos, 2*rope_dim] fp32: row starts with cos(half), sin(half)."""
    half = rope_dim // 2
    inv_freq = 1.0 / (10000.0 ** (torch.arange(half, dtype=torch.float32) / half))
    pos = torch.arange(max_pos, dtype=torch.float32).unsqueeze(1)
    freqs = pos * inv_freq.unsqueeze(0)
    cache = torch.zeros(max_pos, 2 * rope_dim, dtype=torch.float32)
    cache[:, :half] = freqs.cos()
    cache[:, half:rope_dim] = freqs.sin()
    return cache


def _make_positions(rows, pos_mode, max_pos):
    if pos_mode == 1:  # contiguous
        pos = 100 + torch.arange(rows, dtype=torch.int64)
    elif pos_mode == 2:  # identical
        pos = torch.full((rows,), max_pos // 2 + 77, dtype=torch.int64)
    elif pos_mode == 3:  # mixed contiguous / identical / irregular
        r = torch.arange(rows, dtype=torch.int64)
        pos = (r * 37 + 11) % max_pos
        pos[r < 32] = 10 + r[r < 32]
        mid = (r >= 32) & (r < 96)
        pos[mid] = max_pos // 3 + 5
    else:  # irregular
        r = torch.arange(rows, dtype=torch.int64)
        pos = (r * 37 + 11) % max_pos
    return pos


def fused_qkv_rmsnorm_rope_pa_kv_cache_torch(
        x, weight, q_gamma, k_gamma, cos_sin_cache, positions, q_bias, k_bias,
        q_heads, kv_heads, rope_dim, has_bias, row_ids=None):
    """Reference matching kernel semantics: bf16 projection output, fp32
    RMSNorm/RoPE, final bf16 output; V is the raw bf16 projection."""
    rows = x.shape[0] * x.shape[1]
    hidden = x.shape[2]
    x_flat = x.reshape(rows, hidden)
    positions_flat = positions.reshape(-1)
    if row_ids is not None:
        x_flat = x_flat[row_ids]
        positions_flat = positions_flat[row_ids]
    rows = x_flat.shape[0]
    proj = torch.matmul(x_flat.float(), weight.float().t())
    proj_bf = proj.to(torch.bfloat16)
    proj_f = proj_bf.float()

    q_cols = q_heads * HEAD_DIM
    q = proj_f[:, :q_cols].reshape(rows, q_heads, HEAD_DIM)
    kv = proj_bf[:, q_cols:].reshape(rows, kv_heads, 2, HEAD_DIM)
    k = kv[:, :, 0, :].float()
    v = kv[:, :, 1, :]

    if has_bias:
        q = q + q_bias.float().reshape(1, q_heads, HEAD_DIM)
        k = k + k_bias.float().reshape(1, kv_heads, HEAD_DIM)

    def rms(t, gamma):
        var = t.pow(2).mean(dim=-1, keepdim=True)
        return t * torch.rsqrt(var + 1e-6) * gamma.float().reshape(1, 1, HEAD_DIM)

    q = rms(q, q_gamma)
    k = rms(k, k_gamma)

    cache_rows = cos_sin_cache[positions_flat.long()]
    half = rope_dim // 2
    cos = cache_rows[:, :half].unsqueeze(1)
    sin = cache_rows[:, half:rope_dim].unsqueeze(1)
    if rope_dim == HEAD_DIM:
        q1, q2 = q[..., :half], q[..., half:]
        k1, k2 = k[..., :half], k[..., half:]
        q = torch.cat([q1 * cos - q2 * sin, q2 * cos + q1 * sin], dim=-1)
        k = torch.cat([k1 * cos - k2 * sin, k2 * cos + k1 * sin], dim=-1)
    else:
        q_new = q.clone()
        k_new = k.clone()
        q1, q2 = q[..., :half], q[..., half:rope_dim]
        k1, k2 = k[..., :half], k[..., half:rope_dim]
        q_new[..., :half] = q1 * cos - q2 * sin
        q_new[..., half:rope_dim] = q2 * cos + q1 * sin
        k_new[..., :half] = k1 * cos - k2 * sin
        k_new[..., half:rope_dim] = k2 * cos + k1 * sin
        q, k = q_new, k_new

    return (q.to(torch.bfloat16).reshape(rows, -1),
            k.to(torch.bfloat16).reshape(rows, -1),
            v.to(torch.bfloat16).reshape(rows, -1))


# (name, rows, hidden, q_heads, kv_heads, rope_dim, has_bias, pos_mode,
#  max_pos, full_ref)
CASES = [
    # Qwen 8B main shape: row sweep, tail tiles, multi-batch vector path
    ("qwen_r1", 1, 4096, 32, 8, 128, 0, 0, 40960, True),
    ("qwen_r16", 16, 4096, 32, 8, 128, 0, 0, 40960, True),
    ("qwen_r63", 63, 4096, 32, 8, 128, 0, 0, 40960, True),
    ("qwen_r64", 64, 4096, 32, 8, 128, 0, 0, 40960, True),
    ("qwen_r65", 65, 4096, 32, 8, 128, 0, 0, 40960, True),
    ("qwen_r127", 127, 4096, 32, 8, 128, 0, 0, 40960, True),
    ("qwen_r128", 128, 4096, 32, 8, 128, 0, 0, 40960, True),
    ("qwen_r129", 129, 4096, 32, 8, 128, 0, 0, 40960, False),
    ("qwen_r255", 255, 4096, 32, 8, 128, 0, 0, 40960, False),
    ("qwen_r256", 256, 4096, 32, 8, 128, 0, 0, 40960, False),
    ("qwen_r257", 257, 4096, 32, 8, 128, 0, 0, 40960, False),
    ("qwen_r300", 300, 4096, 32, 8, 128, 0, 0, 40960, False),
    ("qwen_r513", 513, 4096, 32, 8, 128, 0, 0, 40960, False),
    ("qwen_r1000", 1000, 4096, 32, 8, 128, 0, 0, 40960, False),
    ("qwen_r9008", 9008, 4096, 32, 8, 128, 0, 0, 40960, False),
    # Position patterns: contiguous / identical / mixed / small cache
    ("pos_contig_r1000", 1000, 4096, 32, 8, 128, 0, 1, 40960, False),
    ("pos_contig_r9008", 9008, 4096, 32, 8, 128, 0, 1, 40960, False),
    ("pos_same_r1000", 1000, 4096, 32, 8, 128, 0, 2, 40960, False),
    ("pos_mixed_r1000", 1000, 4096, 32, 8, 128, 0, 3, 40960, False),
    ("pos_smallcache_r64", 64, 4096, 32, 8, 128, 0, 1, 1024, True),
    # Bias
    ("bias_r16", 16, 4096, 32, 8, 128, 1, 0, 40960, True),
    ("bias_r128", 128, 4096, 32, 8, 128, 1, 0, 40960, True),
    ("bias_r1000", 1000, 4096, 32, 8, 128, 1, 0, 40960, False),
    ("bias_r9008", 9008, 4096, 32, 8, 128, 1, 0, 40960, False),
    # Partial rope: 32/64/96/128 supported
    ("rope32_r16", 16, 4096, 32, 8, 32, 0, 0, 40960, True),
    ("rope32_r128", 128, 4096, 32, 8, 32, 0, 0, 40960, True),
    ("rope64_r16", 16, 4096, 32, 8, 64, 0, 0, 40960, True),
    ("rope64_r128", 128, 4096, 32, 8, 64, 0, 0, 40960, True),
    ("rope64_r1000", 1000, 4096, 32, 8, 64, 0, 0, 40960, False),
    ("rope96_r128", 128, 4096, 32, 8, 96, 0, 0, 40960, True),
    ("rope64_bias_r16", 16, 4096, 32, 8, 64, 1, 0, 40960, True),
    # Head / hidden variants
    ("heads_16_4_r64", 64, 4096, 16, 4, 128, 0, 0, 40960, True),
    ("heads_8_1_r64", 64, 4096, 8, 1, 128, 0, 0, 40960, True),
    ("heads_4_1_r64", 64, 4096, 4, 1, 128, 0, 0, 40960, True),
    ("heads_3_1_r64", 64, 4096, 3, 1, 128, 0, 0, 40960, True),
    ("heads_64_8_r32", 32, 4096, 64, 8, 128, 0, 0, 40960, True),
    ("hidden_2048_r64", 64, 2048, 32, 8, 128, 0, 0, 40960, True),
    ("hidden_1024_r16", 16, 1024, 32, 8, 128, 0, 0, 40960, True),
    ("hidden_512_r16", 16, 512, 8, 2, 128, 0, 0, 40960, True),
    ("hidden_384_r16", 16, 384, 8, 2, 128, 0, 0, 40960, True),
    ("hidden_300_r16", 16, 300, 8, 2, 128, 0, 0, 40960, True),
]


def _sample_rows(rows):
    ids = [0, 1, 17, 63, 64, 65, 127, 128, rows // 2,
           rows - 49, rows - 48, rows - 2, rows - 1]
    return sorted({min(max(r, 0), rows - 1) for r in ids})


@pytest.mark.parametrize(
    "name,rows,hidden,q_heads,kv_heads,rope_dim,has_bias,pos_mode,max_pos,full_ref",
    CASES)
def test_fused_qkv_rmsnorm_rope_pa_kv_cache(
        name, rows, hidden, q_heads, kv_heads, rope_dim, has_bias, pos_mode,
        max_pos, full_ref):
    if not _get_device():
        return

    torch.manual_seed(20261222)
    columns = (q_heads + 2 * kv_heads) * HEAD_DIM
    x = (torch.randn(1, rows, hidden, dtype=torch.float32) * 0.7).to(torch.bfloat16)
    weight = (torch.randn(columns, hidden, dtype=torch.float32) * 0.05).to(torch.bfloat16)
    q_gamma = (1.0 + 0.2 * torch.randn(HEAD_DIM, dtype=torch.float32)).to(torch.bfloat16)
    k_gamma = (1.0 + 0.2 * torch.randn(HEAD_DIM, dtype=torch.float32)).to(torch.bfloat16)
    cos_sin_cache = _make_cos_sin_cache(rope_dim, max_pos)
    positions = _make_positions(rows, pos_mode, max_pos)
    if has_bias:
        q_bias = (torch.randn(q_heads * HEAD_DIM, dtype=torch.float32) * 0.05).to(torch.bfloat16)
        k_bias = (torch.randn(kv_heads * HEAD_DIM, dtype=torch.float32) * 0.05).to(torch.bfloat16)
    else:
        q_bias = None
        k_bias = None

    row_ids = None if full_ref else _sample_rows(rows)
    q_ref, k_ref, v_ref = fused_qkv_rmsnorm_rope_pa_kv_cache_torch(
        x, weight, q_gamma, k_gamma, cos_sin_cache, positions, q_bias, k_bias,
        q_heads, kv_heads, rope_dim, has_bias, row_ids=row_ids)

    q_npu, k_npu, v_npu = custom_ops.fused_qkv_rmsnorm_rope_pa_kv_cache_npu(
        x.npu(),
        weight.npu(),
        q_gamma.npu(),
        k_gamma.npu(),
        cos_sin_cache.npu(),
        positions.npu(),
        None if q_bias is None else q_bias.npu(),
        None if k_bias is None else k_bias.npu(),
        q_heads,
        kv_heads,
        rope_dim,
        has_bias,
    )
    torch.npu.synchronize()

    q_got = q_npu.cpu()
    k_got = k_npu.cpu()
    v_got = v_npu.cpu()
    if row_ids is not None:
        idx = torch.tensor(row_ids, dtype=torch.long)
        q_got = q_got[idx]
        k_got = k_got[idx]
        v_got = v_got[idx]

    assert tuple(q_got.shape) == (q_ref.shape[0], q_heads * HEAD_DIM)
    assert tuple(k_got.shape) == (k_ref.shape[0], kv_heads * HEAD_DIM)
    assert tuple(v_got.shape) == (v_ref.shape[0], kv_heads * HEAD_DIM)
    torch.testing.assert_close(
        q_got.float(), q_ref.float(), atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(
        k_got.float(), k_ref.float(), atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(
        v_got.float(), v_ref.float(), atol=2e-2, rtol=2e-2)


# (name, batch, seq, hidden, q_heads, kv_heads, rope_dim, has_bias, pos_mode,
#  max_pos, positions_2d, full_ref)
MULTIBATCH_CASES = [
    ("mb_b2_s17_flat_pos", 2, 17, 4096, 32, 8, 128, 0, 0, 40960, False, True),
    ("mb_b3_s65_2d_pos", 3, 65, 4096, 32, 8, 128, 0, 0, 40960, True, True),
    ("mb_b4_s128_rope64_bias_2d", 4, 128, 4096, 32, 8, 64, 1, 0, 40960, True, False),
    ("mb_b5_s1_decode", 5, 1, 4096, 32, 8, 128, 0, 2, 40960, False, True),
    ("mb_b2_s300_heads16_4", 2, 300, 4096, 16, 4, 128, 0, 3, 40960, True, False),
    ("mb_b2_s64_hidden2048", 2, 64, 2048, 8, 2, 128, 0, 1, 1024, False, True),
]


@pytest.mark.parametrize(
    "name,batch,seq,hidden,q_heads,kv_heads,rope_dim,has_bias,pos_mode,"
    "max_pos,positions_2d,full_ref", MULTIBATCH_CASES)
def test_fused_qkv_rmsnorm_rope_pa_kv_cache_multibatch(
        name, batch, seq, hidden, q_heads, kv_heads, rope_dim, has_bias,
        pos_mode, max_pos, positions_2d, full_ref):
    if not _get_device():
        return

    torch.manual_seed(20261222)
    rows = batch * seq
    columns = (q_heads + 2 * kv_heads) * HEAD_DIM
    x = (torch.randn(batch, seq, hidden, dtype=torch.float32) * 0.7).to(torch.bfloat16)
    weight = (torch.randn(columns, hidden, dtype=torch.float32) * 0.05).to(torch.bfloat16)
    q_gamma = (1.0 + 0.2 * torch.randn(HEAD_DIM, dtype=torch.float32)).to(torch.bfloat16)
    k_gamma = (1.0 + 0.2 * torch.randn(HEAD_DIM, dtype=torch.float32)).to(torch.bfloat16)
    cos_sin_cache = _make_cos_sin_cache(rope_dim, max_pos)
    positions = _make_positions(rows, pos_mode, max_pos)
    if positions_2d:
        positions = positions.reshape(batch, seq)
    if has_bias:
        q_bias = (torch.randn(q_heads * HEAD_DIM, dtype=torch.float32) * 0.05).to(torch.bfloat16)
        k_bias = (torch.randn(kv_heads * HEAD_DIM, dtype=torch.float32) * 0.05).to(torch.bfloat16)
    else:
        q_bias = None
        k_bias = None

    row_ids = None if full_ref else _sample_rows(rows)
    q_ref, k_ref, v_ref = fused_qkv_rmsnorm_rope_pa_kv_cache_torch(
        x, weight, q_gamma, k_gamma, cos_sin_cache, positions, q_bias, k_bias,
        q_heads, kv_heads, rope_dim, has_bias, row_ids=row_ids)

    q_npu, k_npu, v_npu = custom_ops.fused_qkv_rmsnorm_rope_pa_kv_cache_npu(
        x.npu(), weight.npu(), q_gamma.npu(), k_gamma.npu(),
        cos_sin_cache.npu(), positions.npu(),
        None if q_bias is None else q_bias.npu(),
        None if k_bias is None else k_bias.npu(),
        q_heads, kv_heads, rope_dim, has_bias)
    torch.npu.synchronize()

    assert tuple(q_npu.shape) == (rows, q_heads * HEAD_DIM)
    assert tuple(k_npu.shape) == (rows, kv_heads * HEAD_DIM)
    assert tuple(v_npu.shape) == (rows, kv_heads * HEAD_DIM)
    q_got = q_npu.cpu()
    k_got = k_npu.cpu()
    v_got = v_npu.cpu()
    if row_ids is not None:
        idx = torch.tensor(row_ids, dtype=torch.long)
        q_got = q_got[idx]
        k_got = k_got[idx]
        v_got = v_got[idx]
    torch.testing.assert_close(q_got.float(), q_ref.float(), atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(k_got.float(), k_ref.float(), atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(v_got.float(), v_ref.float(), atol=2e-2, rtol=2e-2)


# Host-side validation rejects: bad attrs/shapes/dtypes must fail before launch.
REJECT_CASES = [
    ("rope_dim_zero", dict(rope_dim=0, cache_shape=(64, 256))),
    ("rope_dim_16", dict(rope_dim=16, cache_shape=(64, 32))),
    ("rope_dim_48", dict(rope_dim=48, cache_shape=(64, 96))),
    ("rope_dim_80", dict(rope_dim=80, cache_shape=(64, 160))),
    ("rope_dim_100", dict(rope_dim=100, cache_shape=(64, 200))),
    ("rope_dim_63", dict(rope_dim=63, cache_shape=(64, 126))),
    ("rope_dim_129", dict(rope_dim=129, cache_shape=(64, 258))),
    ("cache_stride_too_small", dict(rope_dim=128, cache_shape=(64, 128))),
    ("cache_stride_too_large", dict(rope_dim=64, cache_shape=(64, 256))),
    ("columns_mismatch", dict(weight_rows=4096)),
    ("bias_missing", dict(has_bias=1, pass_bias=False)),
    ("bias_wrong_q_shape", dict(has_bias=1, q_bias_shape=(4096 - 128,),
                                k_bias_shape=(1024,))),
    ("bias_wrong_k_shape", dict(has_bias=1, q_bias_shape=(4096,),
                                k_bias_shape=(1024 - 128,))),
    ("positions_len_mismatch", dict(positions_len=15)),
    ("positions_2d_mismatch", dict(positions_shape=(1, 15))),
    ("positions_rank3", dict(positions_shape=(1, 4, 4))),
    ("x_hidden_mismatch", dict(x_hidden=2048)),
    ("x_rank2", dict(x_rank2=True)),
    ("x_dtype_fp32", dict(x_dtype=torch.float32)),
    ("weight_dtype_fp16", dict(weight_dtype=torch.float16)),
    ("q_gamma_dtype_fp32", dict(q_gamma_dtype=torch.float32)),
    ("k_gamma_dtype_fp16", dict(k_gamma_dtype=torch.float16)),
    ("cache_dtype_bf16", dict(cache_dtype=torch.bfloat16)),
    ("positions_dtype_int32", dict(positions_dtype=torch.int32)),
    ("q_bias_dtype_fp32", dict(has_bias=1, q_bias_dtype=torch.float32)),
    ("k_bias_dtype_fp16", dict(has_bias=1, k_bias_dtype=torch.float16)),
    ("q_heads_zero", dict(q_heads=0, weight_rows=2 * 8 * HEAD_DIM)),
    ("kv_heads_zero", dict(kv_heads=0, weight_rows=32 * HEAD_DIM)),
]


@pytest.mark.parametrize("name,overrides", REJECT_CASES)
def test_fused_qkv_rmsnorm_rope_pa_kv_cache_reject_invalid(name, overrides):
    if not _get_device():
        return

    torch.manual_seed(20261222)
    rows = overrides.get("rows", 16)
    hidden = 4096
    q_heads = overrides.get("q_heads", 32)
    kv_heads = overrides.get("kv_heads", 8)
    rope_dim = overrides.get("rope_dim", 128)
    has_bias = overrides.get("has_bias", 0)
    columns = overrides.get(
        "weight_rows", (q_heads + 2 * kv_heads) * HEAD_DIM)

    x_hidden = overrides.get("x_hidden", hidden)
    x_batch = overrides.get("x_batch", 1)
    if overrides.get("x_rank2", False):
        x = torch.zeros(rows, x_hidden, dtype=overrides.get("x_dtype", torch.bfloat16))
    else:
        x = torch.zeros(x_batch, rows, x_hidden,
                        dtype=overrides.get("x_dtype", torch.bfloat16))
    weight = torch.zeros(columns, hidden,
                         dtype=overrides.get("weight_dtype", torch.bfloat16))
    q_gamma = torch.ones(
        HEAD_DIM, dtype=overrides.get("q_gamma_dtype", torch.bfloat16))
    k_gamma = torch.ones(
        HEAD_DIM, dtype=overrides.get("k_gamma_dtype", torch.bfloat16))
    cache_shape = overrides.get("cache_shape", (64, rope_dim * 2))
    cos_sin_cache = torch.zeros(
        cache_shape, dtype=overrides.get("cache_dtype", torch.float32))
    pos_dtype = overrides.get("positions_dtype", torch.int64)
    if "positions_shape" in overrides:
        positions = torch.zeros(overrides["positions_shape"], dtype=pos_dtype)
    else:
        pos_len = overrides.get("positions_len", rows)
        positions = torch.zeros(pos_len, dtype=pos_dtype)
    if has_bias and overrides.get("pass_bias", True):
        q_bias_shape = overrides.get("q_bias_shape", (q_heads * HEAD_DIM,))
        k_bias_shape = overrides.get("k_bias_shape", (kv_heads * HEAD_DIM,))
        q_bias = torch.zeros(
            q_bias_shape,
            dtype=overrides.get("q_bias_dtype", torch.bfloat16)).npu()
        k_bias = torch.zeros(
            k_bias_shape,
            dtype=overrides.get("k_bias_dtype", torch.bfloat16)).npu()
    else:
        q_bias = None
        k_bias = None

    with pytest.raises((RuntimeError, AssertionError)):
        custom_ops.fused_qkv_rmsnorm_rope_pa_kv_cache_npu(
            x.npu(), weight.npu(), q_gamma.npu(), k_gamma.npu(),
            cos_sin_cache.npu(), positions.npu(), q_bias, k_bias,
            q_heads, kv_heads, rope_dim, has_bias)
        torch.npu.synchronize()


SCATTER_CASES = [
    # name, rows, kv_heads, rope_dim, has_bias, num_blocks, block_size,
    # slot_dtype, full_ref
    ("scatter_i32_r16", 16, 8, 128, 0, 4, 8, torch.int32, True),
    ("scatter_i64_r128", 128, 8, 128, 0, 8, 16, torch.int64, True),
    ("scatter_i32_r300", 300, 8, 128, 0, 32, 16, torch.int32, True),
    ("scatter_rope64_bias_r64", 64, 8, 64, 1, 4, 16, torch.int32, True),
]


@pytest.mark.parametrize(
    "name,rows,kv_heads,rope_dim,has_bias,num_blocks,block_size,slot_dtype,full_ref",
    SCATTER_CASES)
def test_fused_qkv_rmsnorm_rope_pa_kv_cache_scatter_cache(
        name, rows, kv_heads, rope_dim, has_bias, num_blocks, block_size,
        slot_dtype, full_ref):
    if not _get_device():
        return

    torch.manual_seed(20261222)
    hidden = 4096
    q_heads = 32
    max_pos = 40960
    columns = (q_heads + 2 * kv_heads) * HEAD_DIM
    x = (torch.randn(1, rows, hidden, dtype=torch.float32) * 0.7).to(torch.bfloat16)
    weight = (torch.randn(columns, hidden, dtype=torch.float32) * 0.05).to(torch.bfloat16)
    q_gamma = (1.0 + 0.2 * torch.randn(HEAD_DIM, dtype=torch.float32)).to(torch.bfloat16)
    k_gamma = (1.0 + 0.2 * torch.randn(HEAD_DIM, dtype=torch.float32)).to(torch.bfloat16)
    cos_sin_cache = _make_cos_sin_cache(rope_dim, max_pos)
    positions = _make_positions(rows, 0, max_pos)
    if has_bias:
        q_bias = (torch.randn(q_heads * HEAD_DIM, dtype=torch.float32) * 0.05).to(torch.bfloat16)
        k_bias = (torch.randn(kv_heads * HEAD_DIM, dtype=torch.float32) * 0.05).to(torch.bfloat16)
    else:
        q_bias = None
        k_bias = None

    total_slots = num_blocks * block_size
    # Mix valid unique slots, negative slots, and out-of-range slots.
    slots = torch.randperm(total_slots, dtype=slot_dtype)[:rows]
    if rows >= 4:
        slots[0] = -1
        slots[1] = total_slots
        slots[2] = total_slots + 7
    slot_mapping = slots.to(slot_dtype)

    key_cache = (torch.randn(num_blocks, block_size, kv_heads, HEAD_DIM) * 0.3).to(torch.bfloat16)
    value_cache = (torch.randn(num_blocks, block_size, kv_heads, HEAD_DIM) * 0.3).to(torch.bfloat16)
    key_cache_ref = key_cache.clone()
    value_cache_ref = value_cache.clone()

    row_ids = None if full_ref else _sample_rows(rows)
    q_ref, k_ref, v_ref = fused_qkv_rmsnorm_rope_pa_kv_cache_torch(
        x, weight, q_gamma, k_gamma, cos_sin_cache, positions, q_bias, k_bias,
        q_heads, kv_heads, rope_dim, has_bias, row_ids=row_ids)
    if row_ids is None:
        k_all, v_all = k_ref, v_ref
    else:
        k_all, v_all = fused_qkv_rmsnorm_rope_pa_kv_cache_torch(
            x, weight, q_gamma, k_gamma, cos_sin_cache, positions, q_bias,
            k_bias, q_heads, kv_heads, rope_dim, has_bias)[1:3]
    flat_k = key_cache_ref.view(-1, kv_heads * HEAD_DIM)
    flat_v = value_cache_ref.view(-1, kv_heads * HEAD_DIM)
    for i in range(rows):
        slot = int(slot_mapping[i].item())
        if 0 <= slot < total_slots:
            flat_k[slot] = k_all[i]
            flat_v[slot] = v_all[i]

    key_cache_npu = key_cache.npu()
    value_cache_npu = value_cache.npu()
    q_npu, k_npu, v_npu = custom_ops.fused_qkv_rmsnorm_rope_pa_kv_cache_npu(
        x.npu(), weight.npu(), q_gamma.npu(), k_gamma.npu(),
        cos_sin_cache.npu(), positions.npu(),
        None if q_bias is None else q_bias.npu(),
        None if k_bias is None else k_bias.npu(),
        q_heads, kv_heads, rope_dim, has_bias,
        slot_mapping=slot_mapping.npu(),
        key_cache=key_cache_npu,
        value_cache=value_cache_npu)
    torch.npu.synchronize()

    q_got = q_npu.cpu()
    k_got = k_npu.cpu()
    v_got = v_npu.cpu()
    if row_ids is not None:
        idx = torch.tensor(row_ids, dtype=torch.long)
        q_got, k_got, v_got = q_got[idx], k_got[idx], v_got[idx]
    torch.testing.assert_close(q_got.float(), q_ref.float(), atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(k_got.float(), k_ref.float(), atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(v_got.float(), v_ref.float(), atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(
        key_cache_npu.cpu().float(), key_cache_ref.float(), atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(
        value_cache_npu.cpu().float(), value_cache_ref.float(), atol=2e-2, rtol=2e-2)


MULTIBATCH_SCATTER_CASES = [
    # name, batch, seq, kv_heads, rope_dim, has_bias, num_blocks, block_size,
    # slot_dtype, metadata_2d
    ("mb_scatter_b2_s64_2d", 2, 64, 8, 128, 0, 8, 16, torch.int32, True),
    ("mb_scatter_b3_s33_flat_i64", 3, 33, 8, 64, 1, 16, 16, torch.int64, False),
]


@pytest.mark.parametrize(
    "name,batch,seq,kv_heads,rope_dim,has_bias,num_blocks,block_size,"
    "slot_dtype,metadata_2d", MULTIBATCH_SCATTER_CASES)
def test_fused_qkv_rmsnorm_rope_pa_kv_cache_multibatch_scatter_cache(
        name, batch, seq, kv_heads, rope_dim, has_bias, num_blocks,
        block_size, slot_dtype, metadata_2d):
    if not _get_device():
        return

    torch.manual_seed(20261222)
    rows = batch * seq
    hidden = 4096
    q_heads = 32
    max_pos = 40960
    columns = (q_heads + 2 * kv_heads) * HEAD_DIM
    x = (torch.randn(batch, seq, hidden, dtype=torch.float32) * 0.7).to(torch.bfloat16)
    weight = (torch.randn(columns, hidden, dtype=torch.float32) * 0.05).to(torch.bfloat16)
    q_gamma = (1.0 + 0.2 * torch.randn(HEAD_DIM, dtype=torch.float32)).to(torch.bfloat16)
    k_gamma = (1.0 + 0.2 * torch.randn(HEAD_DIM, dtype=torch.float32)).to(torch.bfloat16)
    cos_sin_cache = _make_cos_sin_cache(rope_dim, max_pos)
    positions = _make_positions(rows, 0, max_pos)
    if has_bias:
        q_bias = (torch.randn(q_heads * HEAD_DIM, dtype=torch.float32) * 0.05).to(torch.bfloat16)
        k_bias = (torch.randn(kv_heads * HEAD_DIM, dtype=torch.float32) * 0.05).to(torch.bfloat16)
    else:
        q_bias = None
        k_bias = None

    total_slots = num_blocks * block_size
    slots = torch.randperm(total_slots, dtype=slot_dtype)[:rows]
    slots[0] = -1
    slots[1] = total_slots
    slots[2] = total_slots + 7
    slot_mapping = slots.to(slot_dtype)
    slot_mapping_flat = slot_mapping.reshape(-1)

    key_cache = (torch.randn(num_blocks, block_size, kv_heads, HEAD_DIM) * 0.3).to(torch.bfloat16)
    value_cache = (torch.randn(num_blocks, block_size, kv_heads, HEAD_DIM) * 0.3).to(torch.bfloat16)
    key_cache_ref = key_cache.clone()
    value_cache_ref = value_cache.clone()

    q_ref, k_ref, v_ref = fused_qkv_rmsnorm_rope_pa_kv_cache_torch(
        x, weight, q_gamma, k_gamma, cos_sin_cache, positions, q_bias, k_bias,
        q_heads, kv_heads, rope_dim, has_bias)
    flat_k = key_cache_ref.view(-1, kv_heads * HEAD_DIM)
    flat_v = value_cache_ref.view(-1, kv_heads * HEAD_DIM)
    for i in range(rows):
        slot = int(slot_mapping_flat[i].item())
        if 0 <= slot < total_slots:
            flat_k[slot] = k_ref[i]
            flat_v[slot] = v_ref[i]

    if metadata_2d:
        positions = positions.reshape(batch, seq)
        slot_mapping = slot_mapping.reshape(batch, seq)
    key_cache_npu = key_cache.npu()
    value_cache_npu = value_cache.npu()
    q_npu, k_npu, v_npu = custom_ops.fused_qkv_rmsnorm_rope_pa_kv_cache_npu(
        x.npu(), weight.npu(), q_gamma.npu(), k_gamma.npu(),
        cos_sin_cache.npu(), positions.npu(),
        None if q_bias is None else q_bias.npu(),
        None if k_bias is None else k_bias.npu(),
        q_heads, kv_heads, rope_dim, has_bias,
        slot_mapping=slot_mapping.npu(),
        key_cache=key_cache_npu,
        value_cache=value_cache_npu)
    torch.npu.synchronize()

    assert tuple(q_npu.shape) == (rows, q_heads * HEAD_DIM)
    assert tuple(k_npu.shape) == (rows, kv_heads * HEAD_DIM)
    assert tuple(v_npu.shape) == (rows, kv_heads * HEAD_DIM)
    torch.testing.assert_close(
        q_npu.cpu().float(), q_ref.float(), atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(
        k_npu.cpu().float(), k_ref.float(), atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(
        v_npu.cpu().float(), v_ref.float(), atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(
        key_cache_npu.cpu().float(), key_cache_ref.float(), atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(
        value_cache_npu.cpu().float(), value_cache_ref.float(), atol=2e-2, rtol=2e-2)


# Host-side cache validation rejects.
SCATTER_REJECT_CASES = [
    ("partial_cache_inputs", dict(pass_key_cache=False, pass_value_cache=False)),
    ("partial_value_cache", dict(pass_value_cache=False)),
    ("slot_rank3", dict(slot_shape=(1, 16, 1))),
    ("slot_2d_batch_mismatch", dict(slot_shape=(2, 8))),
    ("slot_len_mismatch", dict(slot_len=15)),
    ("slot_dtype_fp32", dict(slot_dtype=torch.float32)),
    ("cache_rank3", dict(key_cache_shape=(4 * 8, 8, HEAD_DIM),
                         value_cache_shape=(4 * 8, 8, HEAD_DIM))),
    ("cache_rank5", dict(key_cache_shape=(4, 8, 8, 1, HEAD_DIM),
                         value_cache_shape=(4, 8, 8, 1, HEAD_DIM))),
    ("cache_wrong_kv_heads", dict(key_cache_shape=(4, 8, 4, HEAD_DIM))),
    ("cache_wrong_head_dim", dict(key_cache_shape=(4, 8, 8, 64))),
    ("cache_dtype_fp16", dict(cache_dtype=torch.float16)),
    ("value_cache_blocks_mismatch", dict(value_cache_shape=(5, 8, 8, HEAD_DIM))),
    ("value_cache_blocksize_mismatch", dict(value_cache_shape=(4, 16, 8, HEAD_DIM))),
]


@pytest.mark.parametrize("name,overrides", SCATTER_REJECT_CASES)
def test_fused_qkv_rmsnorm_rope_pa_kv_cache_scatter_reject_invalid(name, overrides):
    if not _get_device():
        return

    rows = 16
    hidden = 4096
    q_heads, kv_heads, rope_dim = 32, 8, 128
    columns = (q_heads + 2 * kv_heads) * HEAD_DIM
    x = torch.zeros(1, rows, hidden, dtype=torch.bfloat16)
    weight = torch.zeros(columns, hidden, dtype=torch.bfloat16)
    gamma = torch.ones(HEAD_DIM, dtype=torch.bfloat16)
    cos_sin_cache = torch.zeros(64, rope_dim * 2, dtype=torch.float32)
    positions = torch.zeros(rows, dtype=torch.int64)
    slot_len = overrides.get("slot_len", rows)
    slot_dtype = overrides.get("slot_dtype", torch.int32)
    if "slot_shape" in overrides:
        slot_mapping = torch.zeros(overrides["slot_shape"], dtype=slot_dtype)
    else:
        slot_mapping = torch.zeros(slot_len, dtype=slot_dtype)
    cache_dtype = overrides.get("cache_dtype", torch.bfloat16)
    key_cache = torch.zeros(
        overrides.get("key_cache_shape", (4, 8, kv_heads, HEAD_DIM)),
        dtype=cache_dtype)
    value_cache = torch.zeros(
        overrides.get("value_cache_shape", (4, 8, kv_heads, HEAD_DIM)),
        dtype=cache_dtype)
    key_cache_arg = key_cache.npu() if overrides.get("pass_key_cache", True) else None
    value_cache_arg = value_cache.npu() if overrides.get("pass_value_cache", True) else None

    with pytest.raises((RuntimeError, AssertionError)):
        custom_ops.fused_qkv_rmsnorm_rope_pa_kv_cache_npu(
            x.npu(), weight.npu(), gamma.npu(), gamma.npu(),
            cos_sin_cache.npu(), positions.npu(), None, None,
            q_heads, kv_heads, rope_dim, 0,
            slot_mapping=slot_mapping.npu(),
            key_cache=key_cache_arg,
            value_cache=value_cache_arg)
        torch.npu.synchronize()


def test_fused_qkv_rmsnorm_rope_pa_kv_cache_empty_rows():
    """rows=0 short-circuits in the aclnn wrapper and returns empty outputs."""
    if not _get_device():
        return

    rows, hidden, q_heads, kv_heads, rope_dim = 0, 4096, 32, 8, 128
    columns = (q_heads + 2 * kv_heads) * HEAD_DIM
    x = torch.zeros(1, rows, hidden, dtype=torch.bfloat16)
    weight = torch.zeros(columns, hidden, dtype=torch.bfloat16)
    gamma = torch.ones(HEAD_DIM, dtype=torch.bfloat16)
    cos_sin_cache = torch.zeros(64, rope_dim * 2, dtype=torch.float32)
    positions = torch.zeros(rows, dtype=torch.int64)

    q_npu, k_npu, v_npu = custom_ops.fused_qkv_rmsnorm_rope_pa_kv_cache_npu(
        x.npu(), weight.npu(), gamma.npu(), gamma.npu(),
        cos_sin_cache.npu(), positions.npu(), None, None,
        q_heads, kv_heads, rope_dim, 0)
    torch.npu.synchronize()
    assert tuple(q_npu.shape) == (0, q_heads * HEAD_DIM)
    assert tuple(k_npu.shape) == (0, kv_heads * HEAD_DIM)
    assert tuple(v_npu.shape) == (0, kv_heads * HEAD_DIM)
