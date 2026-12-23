"""Unit tests for FusedGdnConvQkvGate Ascend C operator (910B / 910_93 / 950)."""
import math
import numpy as np
import pytest
import torch
import torch_npu  # noqa: F401
import custom_ops


def golden_fused_gdn_conv_qkv_gate(
    qkv: torch.Tensor,
    conv_weight: torch.Tensor,
    conv_cache: torch.Tensor,
    cu_seqlens: torch.Tensor,
    conv_read_indices: torch.Tensor,
    conv_write_indices: torch.Tensor,
    initial_state: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    key_dim: int,
    value_dim: int,
    compute_gate: bool = True,
    cache_col_offset: int = 0,
):
    orig_dtype = qkv.dtype
    T, D = qkv.shape
    K = conv_weight.shape[0]
    hist = K - 1
    Hv = a.shape[1]

    qkv_f = qkv.detach().cpu().to(torch.float64).numpy()
    w_f = conv_weight.detach().cpu().to(torch.float64).numpy()
    cache_out = conv_cache.detach().cpu().clone()
    cache_f = conv_cache.detach().cpu().to(torch.float64).numpy()
    cu = cu_seqlens.detach().cpu().numpy()
    r_idx = conv_read_indices.detach().cpu().numpy()
    w_idx = conv_write_indices.detach().cpu().numpy()
    init_s = initial_state.detach().cpu().numpy()

    out_f = np.zeros((T, D), dtype=np.float64)
    cache_hist = conv_cache.shape[1]
    num_seqs = len(cu) - 1
    for s in range(num_seqs):
        st, ed = int(cu[s]), int(cu[s + 1])
        L = ed - st
        if L <= 0:
            continue
        ri = int(r_idx[s])
        wi = int(w_idx[s])
        if hist > 0 and bool(init_s[s]) and ri >= 0:
            h_buf = cache_f[ri, :hist, cache_col_offset : cache_col_offset + D].copy()
        else:
            h_buf = np.zeros((hist, D), dtype=np.float64)
        seq_in = qkv_f[st:ed]
        full = np.concatenate([h_buf, seq_in], axis=0)
        for t in range(L):
            acc = np.zeros((D,), dtype=np.float64)
            for k in range(K):
                acc += full[t + k] * w_f[k]
            sig = 1.0 / (1.0 + np.exp(-np.clip(acc, -60.0, 60.0)))
            out_f[st + t] = acc * sig
        if wi >= 0:
            if hist > 0:
                new_hist = full[L : L + hist]
                cache_out[wi, :hist, cache_col_offset : cache_col_offset + D] = (
                    torch.from_numpy(new_hist).to(orig_dtype)
                )
            if cache_hist > hist:
                cache_out[wi, hist:, cache_col_offset : cache_col_offset + D] = 0

    out_t = torch.from_numpy(out_f).to(orig_dtype)
    q_ref = out_t[:, :key_dim].contiguous()
    k_ref = out_t[:, key_dim : 2 * key_dim].contiguous()
    v_ref = out_t[:, 2 * key_dim :].contiguous()

    if compute_gate:
        a_f = a.detach().cpu().to(torch.float64).numpy()
        b_f = b.detach().cpu().to(torch.float64).numpy()
        alog_f = a_log.detach().cpu().to(torch.float64).numpy()
        dt_f = dt_bias.detach().cpu().to(torch.float64).numpy()
        x = a_f + dt_f[None, :]
        sp = np.where(x > 20.0, x, np.log1p(np.exp(np.clip(x, -60.0, 20.0))))
        g_ref = torch.from_numpy(-np.exp(alog_f)[None, :] * sp).to(orig_dtype)
        beta_ref = torch.from_numpy(1.0 / (1.0 + np.exp(-np.clip(b_f, -60.0, 60.0)))).to(orig_dtype)
    else:
        g_ref = torch.zeros((T, Hv), dtype=orig_dtype)
        beta_ref = torch.zeros((T, Hv), dtype=orig_dtype)
    return q_ref, k_ref, v_ref, g_ref, beta_ref, cache_out


def _tol(dtype):
    if dtype == torch.bfloat16:
        return 2.0 ** -7, 1e-1
    if dtype == torch.float16:
        return 2.0 ** -8, 5e-2
    return 2.0 ** -13, 1e-2


def _assert_mixed_tol(actual: torch.Tensor, expected: torch.Tensor, dtype, name: str):
    rtol, max_abs_lim = _tol(dtype)
    a = actual.detach().cpu().to(torch.float64)
    e = expected.detach().cpu().to(torch.float64)
    diff = (a - e).abs()
    ok = diff <= (rtol + rtol * e.abs())
    ratio = ok.float().mean().item() if ok.numel() > 0 else 1.0
    max_abs = diff.max().item() if diff.numel() > 0 else 0.0
    assert ratio >= 0.99, f"{name}: matched_ratio={ratio:.6f} < 0.99 (max_abs={max_abs:.6g})"
    assert max_abs <= max_abs_lim, f"{name}: max_abs={max_abs:.6g} > {max_abs_lim}"


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize(
    "seq_lens,key_dim,value_dim,K,Hv,cache_col_offset,extra_cols,compute_gate",
    [
        ([1], 1024, 2048, 4, 16, 0, 0, True),
        ([1, 1, 1, 1], 1024, 2048, 4, 16, 0, 0, True),
        ([4, 4, 4, 4], 1024, 2048, 4, 16, 0, 0, True),
        ([1, 3, 17, 64], 512, 1024, 4, 16, 0, 0, True),
        ([128, 256], 1024, 2048, 4, 16, 128, 256, True),
        ([16, 32], 192, 384, 3, 8, 64, 128, False),
        ([1, 2, 5], 128, 256, 7, 12, 0, 0, True),
    ],
)
def test_fused_gdn_conv_qkv_gate_accuracy(
    dtype, seq_lens, key_dim, value_dim, K, Hv, cache_col_offset, extra_cols, compute_gate
):
    torch.manual_seed(42)
    T = sum(seq_lens)
    D = 2 * key_dim + value_dim
    num_seqs = len(seq_lens)
    num_slots = num_seqs * 2 + 4
    cache_hist = K - 1
    cache_stride = cache_col_offset + D + extra_cols

    cu_list = [0]
    for l in seq_lens:
        cu_list.append(cu_list[-1] + l)

    qkv = (torch.randn(T, D) * 0.5).to(dtype).npu()
    w = (torch.randn(K, D) * 0.3).to(dtype).npu()
    cache = (torch.randn(num_slots, cache_hist, cache_stride) * 0.5).to(dtype).npu()
    cu = torch.tensor(cu_list, dtype=torch.int32).npu()
    r_idx = torch.arange(0, num_seqs, dtype=torch.int32).npu()
    w_idx = torch.arange(num_seqs, 2 * num_seqs, dtype=torch.int32).npu()
    init_s = torch.tensor([i % 2 == 0 for i in range(num_seqs)], dtype=torch.bool).npu()
    a = (torch.randn(T, Hv) * 0.5).to(dtype).npu()
    b = (torch.randn(T, Hv) * 0.5).to(dtype).npu()
    a_log = (torch.randn(Hv) * 0.3 - 1.0).to(torch.float32).npu()
    dt_bias = (torch.randn(Hv) * 0.2).to(torch.float32).npu()

    refs = golden_fused_gdn_conv_qkv_gate(
        qkv, w, cache, cu, r_idx, w_idx, init_s, a, b, a_log, dt_bias,
        key_dim, value_dim, compute_gate=compute_gate, cache_col_offset=cache_col_offset,
    )
    outs = custom_ops.fused_gdn_conv_qkv_gate_npu(
        qkv, w, cache, cu, r_idx, w_idx, init_s, a, b, a_log, dt_bias,
        key_dim, value_dim, compute_gate=compute_gate, cache_col_offset=cache_col_offset,
        inplace_cache=False,
    )
    torch.npu.synchronize()

    for idx, name in enumerate(["q_out", "k_out", "v_out"]):
        _assert_mixed_tol(outs[idx], refs[idx], dtype, name)
    if compute_gate:
        _assert_mixed_tol(outs[3], refs[3], dtype, "g_out")
        _assert_mixed_tol(outs[4], refs[4], dtype, "beta_out")
    assert torch.equal(outs[5].cpu(), refs[5].cpu()), "conv_cache_out mismatch or non-target pollution"


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize(
    "tag,seq_lens,K,extra_hist,inplace,neg_mode",
    [
        ("inplace_decode_b8", [1] * 8, 4, 0, True, False),
        ("inplace_prefill_multisplit_t1024", [1024], 4, 1, True, False),
        ("inplace_mixed_neg_and_histpad", [1, 3, 17, 64], 4, 2, True, True),
        ("k1_boundary", [1, 5, 32], 1, 2, True, False),
        ("k8_boundary", [1, 3, 9, 32], 8, 1, True, False),
        ("inbatch_zero_len_seq", [4, 0, 2, 0, 17], 4, 1, True, True),
    ],
)
def test_fused_gdn_conv_qkv_gate_inplace_and_boundaries(
    dtype, tag, seq_lens, K, extra_hist, inplace, neg_mode
):
    torch.manual_seed(123)
    key_dim, value_dim, Hv = 256, 512, 16
    D = 2 * key_dim + value_dim
    T = sum(seq_lens)
    num_seqs = len(seq_lens)
    num_slots = num_seqs * 2 + 4
    cache_hist = max(1, (K - 1) + extra_hist)
    col_off = 128
    cache_stride = col_off + D + 128

    cu_list = [0]
    for l in seq_lens:
        cu_list.append(cu_list[-1] + l)

    qkv = (torch.randn(T, D) * 0.5).to(dtype).npu()
    w = (torch.randn(K, D) * 0.3).to(dtype).npu()
    cache = (torch.randn(num_slots, cache_hist, cache_stride) * 0.5).to(dtype).npu()
    cu = torch.tensor(cu_list, dtype=torch.int32).npu()
    r_idx = torch.arange(0, num_seqs, dtype=torch.int32)
    w_idx = r_idx.clone() if inplace else torch.arange(num_seqs, 2 * num_seqs, dtype=torch.int32)
    if neg_mode and num_seqs >= 3:
        r_idx[0] = -1
        w_idx[-1] = -1
    r_idx = r_idx.npu()
    w_idx = w_idx.npu()
    init_s = torch.tensor([True if i % 2 == 0 else False for i in range(num_seqs)], dtype=torch.bool).npu()
    a = (torch.randn(T, Hv) * 0.5).to(dtype).npu()
    b = (torch.randn(T, Hv) * 0.5).to(dtype).npu()
    a_log = (torch.randn(Hv) * 0.3 - 1.0).to(torch.float32).npu()
    dt_bias = (torch.randn(Hv) * 0.2).to(torch.float32).npu()

    refs = golden_fused_gdn_conv_qkv_gate(
        qkv, w, cache, cu, r_idx, w_idx, init_s, a, b, a_log, dt_bias,
        key_dim, value_dim, compute_gate=True, cache_col_offset=col_off,
    )
    outs = custom_ops.fused_gdn_conv_qkv_gate_npu(
        qkv, w, cache, cu, r_idx, w_idx, init_s, a, b, a_log, dt_bias,
        key_dim, value_dim, compute_gate=True, cache_col_offset=col_off,
        inplace_cache=inplace,
    )
    torch.npu.synchronize()

    for idx, name in enumerate(["q_out", "k_out", "v_out", "g_out", "beta_out"]):
        _assert_mixed_tol(outs[idx], refs[idx], dtype, f"{tag}:{name}")
    assert torch.equal(outs[5].cpu(), refs[5].cpu()), f"{tag}: conv_cache_out mismatch"
    if inplace:
        assert outs[5].data_ptr() == cache.data_ptr(), f"{tag}: expected in-place cache alias"
