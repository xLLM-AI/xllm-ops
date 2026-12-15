# Copyright 2026 The xLLM Authors. All Rights Reserved.
"""FusedGdnConvQkvGate tests via the repository custom_ops / ACLNN integration."""
import pytest
import torch

torch_npu = pytest.importorskip("torch_npu")
custom_ops = pytest.importorskip("custom_ops")


def reference(qkv, conv_weight, conv_cache, cu_seqlens, conv_read_indices,
              conv_write_indices, initial_state, a, b, a_log, dt_bias,
              key_dim, value_dim, compute_gate=True, cache_col_offset=0):
    qkv64 = qkv.double()
    w64 = conv_weight.double()
    cache_in = conv_cache.double()
    cache_out = cache_in.clone()
    kernel_size, conv_dim = w64.shape
    hist = kernel_size - 1
    cache_hist = cache_in.shape[1]
    col_off = int(cache_col_offset)
    cu = cu_seqlens.long().tolist()
    ri = conv_read_indices.long().tolist()
    wi = conv_write_indices.long().tolist()
    ini = initial_state.bool().tolist()
    num_tokens = qkv64.shape[0]
    conv_out = torch.zeros((num_tokens, conv_dim), dtype=torch.float64)
    for s in range(len(cu) - 1):
        s0, s1 = int(cu[s]), int(cu[s + 1])
        seq_len = s1 - s0
        if seq_len <= 0:
            continue
        seq = qkv64[s0:s1]
        if hist > 0:
            if ini[s] and ri[s] >= 0:
                prefix = cache_in[ri[s], :hist, col_off:col_off + conv_dim].clone()
            else:
                prefix = torch.zeros((hist, conv_dim), dtype=torch.float64)
            full = torch.cat([prefix, seq], dim=0)
        else:
            full = seq
        acc = torch.zeros((seq_len, conv_dim), dtype=torch.float64)
        for k in range(kernel_size):
            acc = acc + full[k:k + seq_len] * w64[k]
        conv_out[s0:s1] = acc * torch.sigmoid(acc)
        if wi[s] >= 0:
            if hist > 0:
                cache_out[wi[s], :hist, col_off:col_off + conv_dim] = full[-hist:]
            if cache_hist > hist:
                cache_out[wi[s], hist:cache_hist, col_off:col_off + conv_dim] = 0.0
    q_out, k_out, v_out = torch.split(conv_out, [int(key_dim), int(key_dim), int(value_dim)], dim=-1)
    if compute_gate:
        x = a.double() + dt_bias.double()
        softplus = torch.where(x > 0.0, x + torch.log1p(torch.exp(-x)), torch.log1p(torch.exp(x)))
        g_out = -torch.exp(a_log.double()) * softplus
        beta_out = torch.sigmoid(b.double())
    else:
        g_out = torch.zeros_like(a.double())
        beta_out = torch.zeros_like(b.double())
    return q_out, k_out, v_out, g_out, beta_out, cache_out


def check(actual, expected, dtype):
    a = actual.detach().cpu().double()
    g = expected
    assert tuple(a.shape) == tuple(g.shape)
    atol, rtol, max_const = {
        torch.bfloat16: (2.0 ** -7, 2.0 ** -7, 1e-1),
        torch.float16: (2.0 ** -8, 2.0 ** -8, 5e-2),
        torch.float32: (2.0 ** -13, 2.0 ** -13, 1e-2),
    }[dtype]
    err = (a - g).abs()
    if a.numel():
        assert (err <= atol + rtol * g.abs()).double().mean().item() >= 0.99
        assert err.max().item() <= max(atol * 8, max_const)


def run_case(seq_lens, key_dim=64, value_dim=128, num_value_heads=4, kernel_size=4,
             cache_hist=None, cache_stride=None, cache_col_offset=0, initial_state=None,
             dtype=torch.bfloat16, slot_mode="disjoint", compute_gate=True, seed=7):
    gen = torch.Generator().manual_seed(seed)
    conv_dim = 2 * key_dim + value_dim
    num_seqs = len(seq_lens)
    num_tokens = sum(seq_lens)
    if cache_hist is None:
        cache_hist = kernel_size - 1
    if cache_stride is None:
        cache_stride = cache_col_offset + conv_dim
    if initial_state is None:
        initial_state = [True] * num_seqs
    num_slots = max(8, 2 * num_seqs)
    qkv = (torch.randn(num_tokens, conv_dim, generator=gen) * 0.5).to(dtype)
    weight = (torch.randn(kernel_size, conv_dim, generator=gen) * 0.5).to(dtype)
    cache = (torch.randn(num_slots, cache_hist, cache_stride, generator=gen) * 0.5).to(dtype)
    cu = [0]
    for length in seq_lens:
        cu.append(cu[-1] + length)
    cu_seqlens = torch.tensor(cu, dtype=torch.int32)
    if slot_mode == "inplace":
        read_idx = torch.arange(num_seqs, dtype=torch.int32)
        write_idx = torch.arange(num_seqs, dtype=torch.int32)
    elif slot_mode == "mixed_neg":
        read_idx = torch.arange(num_seqs, dtype=torch.int32)
        write_idx = torch.arange(num_seqs, 2 * num_seqs, dtype=torch.int32)
        if num_seqs >= 2:
            write_idx[-1] = -1
        if num_seqs >= 3:
            read_idx[0] = -1
    else:
        read_idx = torch.arange(num_seqs, dtype=torch.int32)
        write_idx = torch.arange(num_seqs, 2 * num_seqs, dtype=torch.int32)
    init = torch.tensor(initial_state, dtype=torch.bool)
    a = (torch.randn(num_tokens, num_value_heads, generator=gen) * 0.5).to(dtype)
    b = (torch.randn(num_tokens, num_value_heads, generator=gen) * 0.5).to(dtype)
    a_log = (torch.randn(num_value_heads, generator=gen) * 0.5).to(torch.float32)
    dt_bias = (torch.randn(num_value_heads, generator=gen) * 0.5).to(torch.float32)

    expected = reference(qkv, weight, cache.clone(), cu_seqlens, read_idx, write_idx, init,
                         a, b, a_log, dt_bias, key_dim, value_dim, compute_gate, cache_col_offset)
    dev = lambda t: t.npu() if isinstance(t, torch.Tensor) else t
    cache_dev = dev(cache.clone())
    out = custom_ops.fused_gdn_conv_qkv_gate_npu(
        dev(qkv), dev(weight), cache_dev, dev(cu_seqlens), dev(read_idx), dev(write_idx),
        dev(init), dev(a), dev(b), dev(a_log), dev(dt_bias),
        key_dim, value_dim, compute_gate, cache_col_offset)
    torch.npu.synchronize()
    assert tuple(out[0].shape) == (num_tokens, key_dim)
    assert tuple(out[1].shape) == (num_tokens, key_dim)
    assert tuple(out[2].shape) == (num_tokens, value_dim)
    assert tuple(out[3].shape) == (num_tokens, num_value_heads)
    assert tuple(out[4].shape) == (num_tokens, num_value_heads)
    for name, actual, gold in zip(("q", "k", "v", "g", "beta", "cache"), out, expected):
        if name == "cache" and dtype == torch.bfloat16:
            assert torch.equal(actual.cpu().double(), gold)
        elif name in ("g", "beta") and not compute_gate:
            assert torch.equal(actual.cpu().double(), gold)
        else:
            check(actual, gold, dtype)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("kernel_size", [1, 2, 3, 4, 5, 7, 8])
def test_kernel_sizes(dtype, kernel_size):
    run_case([1, 3, 37], kernel_size=kernel_size, dtype=dtype, seed=kernel_size)


@pytest.mark.parametrize("slot_mode", ["disjoint", "inplace", "mixed_neg"])
def test_slot_modes(slot_mode):
    run_case([1, 4, 33, 65], slot_mode=slot_mode, initial_state=[True, False, True, False])
    run_case([70], slot_mode=slot_mode, initial_state=[True])


def test_offset_and_hist_padding():
    run_case([5, 19], kernel_size=4, cache_hist=6, cache_stride=256 + 256 + 128,
             cache_col_offset=256, initial_state=[True, True])
    run_case([1, 7], kernel_size=5, cache_hist=4, cache_stride=384 + 128,
             cache_col_offset=128, initial_state=[False, True])


def test_compute_gate_false():
    run_case([2, 5], compute_gate=False)


def test_long_single_sequence():
    run_case([512], kernel_size=4, key_dim=64, value_dim=128, dtype=torch.bfloat16)


def test_empty_tokens():
    qkv = torch.empty((0, 64), dtype=torch.bfloat16, device="npu")
    weight = torch.zeros((4, 64), dtype=torch.bfloat16, device="npu")
    cache = torch.zeros((8, 3, 64), dtype=torch.bfloat16, device="npu")
    cu = torch.tensor([0], dtype=torch.int32, device="npu")
    idx = torch.empty((0,), dtype=torch.int32, device="npu")
    init = torch.empty((0,), dtype=torch.bool, device="npu")
    a = torch.empty((0, 4), dtype=torch.bfloat16, device="npu")
    a_log = torch.zeros((4,), dtype=torch.float32, device="npu")
    out = custom_ops.fused_gdn_conv_qkv_gate_npu(
        qkv, weight, cache, cu, idx, idx, init, a, a, a_log, a_log,
        16, 32, True, 0)
    torch.npu.synchronize()
    for t in out[:5]:
        assert t.numel() == 0
